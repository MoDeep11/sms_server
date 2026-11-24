"""MLflow client plugin: send Cloudflare Access service-token headers with every request.

MLflow 3.18.0 has no built-in setting for custom headers (MLFLOW_TRACKING_USERNAME/PASSWORD/TOKEN
only produce an Authorization header, which Cloudflare Access does not read). The supported hook is
the ``mlflow.request_header_provider`` entry point: ``mlflow.utils.rest_utils.http_request`` merges the
headers of every provider into each REST call, including artifact uploads/downloads through the
tracking server's artifact proxy.

The environment variable names below are defined BY THIS PLUGIN (not by MLflow or Cloudflare)::

    SMS_CF_ACCESS_CLIENT_ID=<service token Client ID>
    SMS_CF_ACCESS_CLIENT_SECRET=<service token Client Secret>

Cloudflare's header names are fixed: ``CF-Access-Client-Id`` and ``CF-Access-Client-Secret``.
When either variable is unset the provider is inactive and MLflow behaves exactly as before.
"""
import os

CLIENT_ID_ENV = "SMS_CF_ACCESS_CLIENT_ID"
CLIENT_SECRET_ENV = "SMS_CF_ACCESS_CLIENT_SECRET"


class CloudflareAccessHeaderProvider:
    def in_context(self):
        return bool(os.environ.get(CLIENT_ID_ENV) and os.environ.get(CLIENT_SECRET_ENV))

    def request_headers(self):
        return {
            "CF-Access-Client-Id": os.environ[CLIENT_ID_ENV],
            "CF-Access-Client-Secret": os.environ[CLIENT_SECRET_ENV],
        }
