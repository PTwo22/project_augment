CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS ar_anchors (
    id SERIAL PRIMARY KEY,
    anchor_code TEXT UNIQUE NOT NULL,
    floor_level INT NOT NULL DEFAULT 0,
    geom GEOGRAPHY(POINT, 4326) NOT NULL
);

INSERT INTO ar_anchors (anchor_code, floor_level, geom)
VALUES ('aruco:6x6_250:1', 0, ST_SetSRID(ST_MakePoint(144.9631, -37.8136), 4326)::geography)
ON CONFLICT (anchor_code) DO NOTHING;

SELECT id, anchor_code, floor_level, ST_AsText(geom)
FROM ar_anchors;