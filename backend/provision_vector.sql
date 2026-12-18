BEGIN;
SET LOCAL search_path = pg_catalog;
CREATE SCHEMA IF NOT EXISTS km_extensions AUTHORIZATION CURRENT_USER;
REVOKE ALL ON SCHEMA km_extensions FROM PUBLIC;
DO $acl$
BEGIN
    IF EXISTS (
        SELECT FROM pg_namespace n
        WHERE n.nspname = 'km_extensions'
          AND (
              n.nspowner <> current_user::regrole
              OR EXISTS (
                  SELECT FROM aclexplode(n.nspacl) a
                  WHERE a.privilege_type = 'CREATE' AND a.grantee <> n.nspowner
              )
          )
    ) THEN
        RAISE EXCEPTION 'Unexpected extension schema privileges';
    END IF;
END
$acl$;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA km_extensions VERSION '1.0.0';
DO $check$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_catalog.pg_extension e
        JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace
        WHERE e.extname = 'vector' AND e.extversion = '1.0.0'
          AND n.nspname = 'km_extensions'
    ) THEN
        RAISE EXCEPTION 'Expected vector 1.0.0 in km_extensions';
    END IF;
    IF current_setting('server_encoding') <> 'UTF8' THEN
        RAISE EXCEPTION 'Expected UTF8';
    END IF;
END
$check$;
COMMIT;
