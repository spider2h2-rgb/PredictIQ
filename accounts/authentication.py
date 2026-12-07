"""Custom JWT authentication backend mapped to accounts.AppUser."""

from __future__ import annotations

from rest_framework import exceptions
from rest_framework.authentication import BaseAuthentication, get_authorization_header
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.tokens import AccessToken

from accounts.models import AppUser, RevokedToken


class AppUserJWTAuthentication(BaseAuthentication):
    """Authenticate Bearer JWTs against the custom AppUser (`user`) table."""

    keyword = b"bearer"

    def authenticate(self, request):
        auth = get_authorization_header(request).split()
        if not auth or auth[0].lower() != self.keyword:
            return None

        if len(auth) != 2:
            raise exceptions.AuthenticationFailed("Invalid Authorization header format.")

        raw_token = auth[1].decode("utf-8")
        try:
            token = AccessToken(raw_token)
        except TokenError as exc:
            raise exceptions.AuthenticationFailed(f"Invalid or expired token: {exc}") from exc

        jti = str(token.get("jti", ""))
        if jti and RevokedToken.objects.filter(jti=jti).exists():
            raise exceptions.AuthenticationFailed("Token has been revoked.")

        user_id = token.get("user_id")
        try:
            user = AppUser.objects.get(id=user_id, is_active=True)
        except AppUser.DoesNotExist as exc:
            raise exceptions.AuthenticationFailed("User not found or inactive.") from exc

        return (user, token)

    def authenticate_header(self, request) -> str:
        return "Bearer"
