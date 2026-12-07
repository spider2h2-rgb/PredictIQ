"""Django admin registrations for accounts."""

from django.contrib import admin

from accounts.models import AppUser


@admin.register(AppUser)
class AppUserAdmin(admin.ModelAdmin):
    """Admin view for the `user` table."""

    list_display = ("id", "username", "email")
    search_fields = ("username", "email")
