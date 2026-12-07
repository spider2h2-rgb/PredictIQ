"""Role-based permission classes for PredictIQ."""

from rest_framework.permissions import SAFE_METHODS, BasePermission


class IsAdminOrEngineer(BasePermission):
    """Allow read access to any authenticated user; write access to admin/engineer."""

    def has_permission(self, request, view) -> bool:
        user = request.user
        if not user or not getattr(user, "is_authenticated", False):
            return False
        if request.method in SAFE_METHODS:
            return True
        return getattr(user, "role", "operator") in {"admin", "engineer"}


class IsAdminRole(BasePermission):
    """Allow access exclusively to admin users."""

    def has_permission(self, request, view) -> bool:
        user = request.user
        return bool(
            user
            and getattr(user, "is_authenticated", False)
            and getattr(user, "role", "") == "admin"
        )
