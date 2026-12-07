"""MySQL/MariaDB backend extending Django's mysql backend for XAMPP MariaDB 10.4."""

from django.db.backends.mysql.base import DatabaseWrapper as MySQLDatabaseWrapper
from django.db.backends.mysql.features import DatabaseFeatures as MySQLDatabaseFeatures
from django.utils.functional import cached_property


class MariaDB104DatabaseFeatures(MySQLDatabaseFeatures):
    """Adjust feature flags so Django 6.1 operates cleanly with MariaDB 10.4.x."""

    @cached_property
    def minimum_database_version(self):
        if self.connection.mysql_is_mariadb:
            return (10, 4)
        return (8, 0)

    @cached_property
    def can_return_columns_from_insert(self):
        return self.connection.mysql_is_mariadb and self.connection.mysql_version >= (10, 5)

    @cached_property
    def has_native_uuid_field(self):
        return self.connection.mysql_is_mariadb and self.connection.mysql_version >= (10, 7)

    @cached_property
    def can_rename_index(self):
        return not self.connection.mysql_is_mariadb or self.connection.mysql_version >= (10, 5, 2)

    @cached_property
    def has_select_for_update_skip_locked(self):
        return not self.connection.mysql_is_mariadb or self.connection.mysql_version >= (10, 6)


class DatabaseWrapper(MySQLDatabaseWrapper):
    """DatabaseWrapper using MariaDB104DatabaseFeatures."""

    features_class = MariaDB104DatabaseFeatures
