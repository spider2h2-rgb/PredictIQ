"""Serializers for AppUser registration, login, and profile management."""

from __future__ import annotations

from django.db.models import Q
from rest_framework import serializers

from accounts.models import AppUser


class AppUserSerializer(serializers.ModelSerializer):
    """Public serializer for AppUser (never exposes password hash)."""

    class Meta:
        model = AppUser
        fields = ("id", "username", "email", "role", "is_active")
        read_only_fields = ("id", "role", "is_active")


class RegisterSerializer(serializers.Serializer):
    """Validates new user registration and hashes password into `pass`."""

    username = serializers.CharField(max_length=150)
    email = serializers.EmailField(max_length=254)
    password = serializers.CharField(min_length=6, write_only=True)
    role = serializers.ChoiceField(
        choices=["admin", "engineer", "operator"],
        default="engineer",
        required=False,
    )

    def validate_username(self, value: str) -> str:
        clean = value.strip()
        if AppUser.objects.filter(username__iexact=clean).exists():
            raise serializers.ValidationError("Username is already registered.")
        return clean

    def validate_email(self, value: str) -> str:
        clean = value.strip().lower()
        if AppUser.objects.filter(email__iexact=clean).exists():
            raise serializers.ValidationError("Email is already registered.")
        return clean

    def create(self, validated_data: dict) -> AppUser:
        user = AppUser(
            username=validated_data["username"],
            email=validated_data["email"],
            role=validated_data.get("role", "engineer"),
        )
        user.set_password(validated_data["password"])
        user.save()
        return user


class LoginSerializer(serializers.Serializer):
    """Validates login by username or email and raw password."""

    username = serializers.CharField(required=False, allow_blank=True)
    email = serializers.EmailField(required=False, allow_blank=True)
    identifier = serializers.CharField(required=False, allow_blank=True)
    password = serializers.CharField(write_only=True)

    def validate(self, attrs: dict) -> dict:
        ident = (
            attrs.get("identifier")
            or attrs.get("username")
            or attrs.get("email")
            or ""
        ).strip()
        password = attrs.get("password", "")
        if not ident:
            raise serializers.ValidationError("Provide username, email, or identifier.")

        user = AppUser.objects.filter(
            Q(username__iexact=ident) | Q(email__iexact=ident)
        ).first()
        if user is None or not user.check_password(password):
            raise serializers.ValidationError("Invalid credentials.")
        if not user.is_active:
            raise serializers.ValidationError("User account is disabled.")

        attrs["user"] = user
        return attrs
