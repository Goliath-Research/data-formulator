# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import openai
import os
import sys
import threading
import time

try:
	import httpx2 as httpx
	import httpcore2 as httpcore
except ImportError:
	import httpx
	import httpcore

from azure.identity import DefaultAzureCredential, get_bearer_token_provider


# Limit for every network operation of a model request, and also for the whole
# request, so a peer that never answers (or answers one byte at a time) cannot
# hold a server thread.
MODEL_REQUEST_TIMEOUT_SECONDS = 4.0

ALLOWED_MODEL_ENDPOINTS_ENV = "DATA_FORMULATOR_ALLOWED_MODEL_ENDPOINTS"
MAX_CONCURRENT_MODEL_CALLS_ENV = "DATA_FORMULATOR_MAX_CONCURRENT_MODEL_CALLS"

# Endpoint names that do not let the caller choose which host is contacted.
BUILTIN_MODEL_ENDPOINTS = ("default", "openai")


def _max_concurrent_model_calls():
	try:
		return max(1, int(os.getenv(MAX_CONCURRENT_MODEL_CALLS_ENV, "2")))
	except ValueError:
		return 2


_model_call_slots = threading.BoundedSemaphore(_max_concurrent_model_calls())


class ModelEndpointNotAllowed(ValueError):
	pass


def allowed_model_endpoints():
	raw = os.getenv(ALLOWED_MODEL_ENDPOINTS_ENV, "")
	return {entry.strip() for entry in raw.split(",") if entry.strip()}


def ensure_model_endpoint_allowed(endpoint):
	if endpoint in BUILTIN_MODEL_ENDPOINTS or endpoint in allowed_model_endpoints():
		return
	raise ModelEndpointNotAllowed(
		f"model endpoint is not allowed; add it to {ALLOWED_MODEL_ENDPOINTS_ENV} to use it"
	)


class _DeadlineStream(httpcore.NetworkStream):

	def __init__(self, stream, deadline):
		self._stream = stream
		self._deadline = deadline

	def _remaining(self, timeout, exc_type):
		remaining = self._deadline - time.monotonic()
		if remaining <= 0:
			raise exc_type("model request exceeded its time limit")
		return remaining if timeout is None else min(timeout, remaining)

	def read(self, max_bytes, timeout=None):
		return self._stream.read(max_bytes, self._remaining(timeout, httpcore.ReadTimeout))

	def write(self, buffer, timeout=None):
		return self._stream.write(buffer, self._remaining(timeout, httpcore.WriteTimeout))

	def close(self):
		self._stream.close()

	def start_tls(self, ssl_context, server_hostname=None, timeout=None):
		stream = self._stream.start_tls(
			ssl_context, server_hostname, self._remaining(timeout, httpcore.ConnectTimeout)
		)
		return _DeadlineStream(stream, self._deadline)

	def get_extra_info(self, info):
		return self._stream.get_extra_info(info)


class _DeadlineBackend(httpcore.NetworkBackend):

	def __init__(self, backend, limit):
		self._backend = backend
		self._limit = limit

	def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
		deadline = time.monotonic() + self._limit
		stream = self._backend.connect_tcp(
			host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
		)
		return _DeadlineStream(stream, deadline)

	def connect_unix_socket(self, path, timeout=None, socket_options=None):
		deadline = time.monotonic() + self._limit
		stream = self._backend.connect_unix_socket(path, timeout=timeout, socket_options=socket_options)
		return _DeadlineStream(stream, deadline)

	def sleep(self, seconds):
		self._backend.sleep(seconds)


class _LimitedModelTransport(httpx.HTTPTransport):
	"""Bounds each model request in time and caps how many run at once across the process."""

	def __init__(self):
		# No keep-alive: the deadline is per connection, so each request gets a fresh one.
		super().__init__(limits=httpx.Limits(max_connections=None, max_keepalive_connections=0))
		self._pool._network_backend = _DeadlineBackend(
			self._pool._network_backend, MODEL_REQUEST_TIMEOUT_SECONDS
		)

	def handle_request(self, request):
		if not _model_call_slots.acquire(blocking=False):
			raise httpx.ConnectError(
				"too many model requests are in progress; try again shortly", request=request
			)
		try:
			response = super().handle_request(request)
			try:
				body = b"".join(response.iter_raw())
			finally:
				response.close()
		finally:
			_model_call_slots.release()
		return httpx.Response(
			status_code=response.status_code,
			headers=response.headers,
			stream=httpx.ByteStream(body),
			extensions=response.extensions,
		)


def _client_options():
	return {
		"timeout": httpx.Timeout(MODEL_REQUEST_TIMEOUT_SECONDS),
		"max_retries": 0,
		"http_client": httpx.Client(transport=_LimitedModelTransport()),
	}


def get_client(endpoint, key):

	endpoint = os.getenv("ENDPOINT") if endpoint == "default" else endpoint

	if key is None or key == "":
		# using azure keyless access method
		token_provider = get_bearer_token_provider(
			DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
		)
		print(token_provider)
		print(endpoint)
		client = openai.AzureOpenAI(
			api_version="2024-02-15-preview",
			azure_endpoint=endpoint,
			azure_ad_token_provider=token_provider,
			**_client_options()
		)
	elif endpoint == 'openai':
		client = openai.OpenAI(api_key=key, **_client_options())
	else:
		client = openai.AzureOpenAI(
			azure_endpoint = endpoint,  
			api_key=key,  
			api_version="2024-02-15-preview",
			**_client_options()
		)
	return client
