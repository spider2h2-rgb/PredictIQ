"""REST API views for JWT authentication and user profiles."""

from __future__ import annotations

from rest_framework import status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.tokens import RefreshToken

from accounts.models import AppUser, RevokedToken
from accounts.serializers import AppUserSerializer, LoginSerializer, RegisterSerializer


def _issue_tokens_for_user(user: AppUser) -> dict[str, str]:
    """Create JWT refresh and access tokens bound to AppUser."""
    refresh = RefreshToken.for_user(user)
    refresh["username"] = user.username
    refresh["role"] = user.role
    return {
        "refresh": str(refresh),
        "access": str(refresh.access_token),
    }


class RegisterView(APIView):
    """POST /api/v1/auth/register/ — Register a new user in MySQL `user` table."""

    permission_classes = [AllowAny]

    def post(self, request):
        serializer = RegisterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        tokens = _issue_tokens_for_user(user)
        return Response(
            {"user": AppUserSerializer(user).data, **tokens},
            status=status.HTTP_201_CREATED,
        )


class LoginView(APIView):
    """POST /api/v1/auth/login/ — Authenticate and return JWT tokens."""

    permission_classes = [AllowAny]

    def post(self, request):
        serializer = LoginSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.validated_data["user"]
        tokens = _issue_tokens_for_user(user)
        return Response({"user": AppUserSerializer(user).data, **tokens})


class RefreshTokenView(APIView):
    """POST /api/v1/auth/refresh/ — Exchange a valid refresh token for a new access token."""

    permission_classes = [AllowAny]

    def post(self, request):
        raw_refresh = request.data.get("refresh")
        if not raw_refresh:
            return Response(
                {"detail": "Refresh token is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            refresh = RefreshToken(raw_refresh)
        except TokenError as exc:
            return Response(
                {"detail": f"Invalid refresh token: {exc}"},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        jti = str(refresh.get("jti", ""))
        if jti and RevokedToken.objects.filter(jti=jti).exists():
            return Response(
                {"detail": "Refresh token has been revoked."},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        user_id = refresh.get("user_id")
        if not AppUser.objects.filter(id=user_id, is_active=True).exists():
            return Response(
                {"detail": "User not found or inactive."},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        return Response({"access": str(refresh.access_token)})


class LogoutView(APIView):
    """POST /api/v1/auth/logout/ — Revoke current access and optional refresh JWTs."""

    permission_classes = [IsAuthenticated]

    def post(self, request):
        access_jti = str(request.auth.get("jti", "")) if request.auth else ""
        if access_jti:
            RevokedToken.objects.get_or_create(jti=access_jti)

        raw_refresh = request.data.get("refresh")
        if raw_refresh:
            try:
                refresh = RefreshToken(raw_refresh)
                ref_jti = str(refresh.get("jti", ""))
                if ref_jti:
                    RevokedToken.objects.get_or_create(jti=ref_jti)
            except TokenError:
                pass

        return Response({"detail": "Logged out successfully."})


class ProfileView(APIView):
    """GET/PATCH /api/v1/auth/profile/ — Inspect or update current user profile."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        return Response(AppUserSerializer(request.user).data)

    def patch(self, request):
        serializer = AppUserSerializer(request.user, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data)
