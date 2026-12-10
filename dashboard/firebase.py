"""Bounded Firebase Realtime Database REST access, without embedded credentials."""
from dataclasses import dataclass
import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


class FirebaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class FirebaseConfig:
    mode: str = "disabled"
    database_url: str = ""
    namespace: str = ""
    path: str = "clinical_ears_v2/events"
    writes: bool = False

    def __post_init__(self):
        if self.mode not in {"disabled", "emulator", "production"}:
            raise ValueError("Firebase mode must be disabled, emulator, or production")
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", self.path):
            raise ValueError("Firebase path must contain plain path components")
        if self.writes and not self.path.startswith("clinical_ears_v2/"):
            raise ValueError("Writes are restricted to the clinical_ears_v2 namespace")
        if self.mode == "disabled":
            return
        parsed = urlsplit(self.database_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            raise ValueError("Firebase URL must be a database origin without credentials or a path")
        if self.mode == "emulator":
            if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
                raise ValueError("Emulator must use HTTP on localhost or 127.0.0.1")
            if not re.fullmatch(r"demo-[A-Za-z0-9_-]+", self.namespace):
                raise ValueError("Emulator namespace must start with demo-")
        elif (parsed.scheme != "https" or parsed.port not in {None, 443}
              or not parsed.hostname or not parsed.hostname.endswith((".firebaseio.com", ".firebasedatabase.app"))):
            raise ValueError("Production requires an HTTPS Firebase Realtime Database origin")

    @classmethod
    def from_environment(cls, writes=False):
        return cls(mode=os.environ.get("CE_FIREBASE_MODE", "disabled"),
                   database_url=os.environ.get("CE_FIREBASE_DATABASE_URL", "").rstrip("/"),
                   namespace=os.environ.get("CE_FIREBASE_NAMESPACE", "demo-clinical-ears"),
                   path=os.environ.get("CE_FIREBASE_PATH", "clinical_ears_v2/events"),
                   writes=writes)


class FirebaseClient:
    def __init__(self, config, session=None):
        self.config = config
        self.session = session

    def _request(self, method, params=None, payload=None):
        config = self.config
        if config.mode == "disabled":
            raise FirebaseError("Firebase is not configured; local testing is available")
        query = dict(params or {})
        if config.mode == "emulator":
            query["ns"] = config.namespace
        url = config.database_url.rstrip("/") + "/" + config.path + ".json"
        if query:
            url += "?" + urlencode(query)
        try:
            if config.mode == "production":
                if self.session is None:
                    import google.auth
                    from google.auth.transport.requests import AuthorizedSession
                    credentials, _ = google.auth.default(scopes=[
                        "https://www.googleapis.com/auth/firebase.database",
                        "https://www.googleapis.com/auth/userinfo.email",
                    ])
                    self.session = AuthorizedSession(credentials)
                response = self.session.request(method, url, json=payload, timeout=10,
                                                allow_redirects=False, stream=True)
                try:
                    if response.status_code != 200:
                        raise FirebaseError(f"Firebase request failed (HTTP {response.status_code}); check access and configuration")
                    chunks = []
                    length = 0
                    for chunk in response.iter_content(65536):
                        length += len(chunk)
                        if length > 2_000_000:
                            raise FirebaseError("Firebase response exceeds the dashboard limit")
                        chunks.append(chunk)
                    return json.loads(b"".join(chunks))
                finally:
                    response.close()
            data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
            request = Request(url, data=data, method=method,
                              headers={"Content-Type": "application/json", "Authorization": "Bearer owner"})
            with urlopen(request, timeout=10) as response:
                raw = response.read(2_000_001)
                if len(raw) > 2_000_000:
                    raise FirebaseError("Firebase response exceeds the dashboard limit")
                return json.loads(raw)
        except FirebaseError:
            raise
        except HTTPError as error:
            raise FirebaseError(f"Firebase request failed (HTTP {error.code}); check access and configuration") from None
        except (URLError, TimeoutError, OSError):
            raise FirebaseError("Firebase connection failed; check the server and network") from None
        except Exception:
            # Credential-library errors can include file paths or sensitive response data.
            raise FirebaseError("Firebase authentication or response failed; check the setup guide") from None

    def recent(self, limit=200):
        if not isinstance(limit, int) or not 1 <= limit <= 200:
            raise ValueError("Firebase event limit must be 1 through 200")
        result = self._request("GET", {"orderBy": json.dumps("$key"), "limitToLast": limit})
        if result is None:
            return []
        if not isinstance(result, dict):
            raise FirebaseError("Firebase events must be an object keyed by event ID")
        return [dict(value, event_id=str(key)) for key, value in result.items() if isinstance(value, dict)]

    def publish(self, event):
        if not self.config.writes:
            raise FirebaseError("Firebase writes are disabled for this dashboard session")
        result = self._request("POST", payload=event)
        if not isinstance(result, dict) or not isinstance(result.get("name"), str):
            raise FirebaseError("Firebase did not confirm the saved event")
        return result["name"]
