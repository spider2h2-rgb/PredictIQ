"""Database models for user authentication storage and JWT revocation."""

from django.contrib.auth.hashers import check_password, make_password
from django.db import models


class AppUser(models.Model):
    """User model mapped to the MySQL `user` table in the `ai` database."""

    ROLE_CHOICES = [
        ("admin", "Admin"),
        ("engineer", "Engineer"),
        ("operator", "Operator"),
    ]

    id = models.AutoField(primary_key=True)
    username = models.CharField(max_length=150, unique=True)
    email = models.EmailField(max_length=254, unique=True)
    password = models.CharField(max_length=255, db_column="pass")
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default="engineer")
    is_active = models.BooleanField(default=True)

    class Meta:
        db_table = "user"

    @property
    def is_authenticated(self) -> bool:
        """Required by DRF IsAuthenticated permission checks."""
        return True

    @property
    def is_anonymous(self) -> bool:
        """Required for Django auth user-like interface compatibility."""
        return False

    def set_password(self, raw_password: str) -> None:
        """Hash and assign a raw password."""
        self.password = make_password(raw_password)

    def check_password(self, raw_password: str) -> bool:
        """Verify a raw password against the stored hash."""
        return check_password(raw_password, self.password)

    def __str__(self) -> str:
        return f"{self.username} ({self.email})"


class RevokedToken(models.Model):
    """Stores revoked JWT IDs (jti) for explicit logout invalidation."""

    jti = models.CharField(max_length=255, unique=True)
    revoked_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "revoked_tokens"

    def __str__(self) -> str:
        return self.jti
