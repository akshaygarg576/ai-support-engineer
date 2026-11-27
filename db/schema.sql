
CREATE TABLE IF NOT EXISTS customers (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    plan TEXT NOT NULL,
    storage_used_gb NUMERIC(10, 2) NOT NULL
        CHECK (storage_used_gb >= 0),
    storage_limit_gb NUMERIC(10, 2) NOT NULL
        CHECK (storage_limit_gb > 0)
);
