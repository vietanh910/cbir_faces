-- Run after selecting cbir_faces. All project-table queries are read-only.
SELECT COUNT(*) AS image_count, COALESCE(SUM(landmark_ok = 1), 0) AS landmark_ok
FROM images;

WITH groups_expected AS (
    SELECT group_name, MAX(end_idx) + 1 AS expected_dim FROM feature_meta GROUP BY group_name
)
SELECT COUNT(*) AS invalid_image_groups
FROM images AS i
CROSS JOIN groups_expected AS e
LEFT JOIN features AS f ON f.image_id = i.id AND f.group_name = e.group_name
WHERE f.image_id IS NULL OR f.dim <> e.expected_dim OR OCTET_LENGTH(f.vector) <> 4 * e.expected_dim;

SELECT group_name, COUNT(*) AS vector_count, MIN(dim) AS min_dim, MAX(dim) AS max_dim,
       SUM(OCTET_LENGTH(vector)) AS payload_bytes
FROM features GROUP BY group_name ORDER BY group_name;

-- IEEE-754 float32 little-endian: the 8 exponent bits occupy bit 7 of byte 3
-- and bits 0..6 of byte 4. Exponent 255 encodes Inf or NaN.
WITH digits AS (
    SELECT 0 AS n UNION ALL SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3 UNION ALL
    SELECT 4 UNION ALL SELECT 5 UNION ALL SELECT 6 UNION ALL SELECT 7 UNION ALL
    SELECT 8 UNION ALL SELECT 9
), offsets AS (
    SELECT u.n + 10*t.n + 100*h.n + 1000*k.n AS idx
    FROM digits AS u CROSS JOIN digits AS t CROSS JOIN digits AS h CROSS JOIN digits AS k
)
SELECT COUNT(*) AS nonfinite_float32
FROM features AS f JOIN offsets AS p ON p.idx < f.dim
WHERE (ORD(SUBSTRING(f.vector, 4*p.idx + 3, 1)) & 128) = 128
  AND (ORD(SUBSTRING(f.vector, 4*p.idx + 4, 1)) & 127) = 127;

SELECT COUNT(*) AS invalid_geometry_rows
FROM images AS i LEFT JOIN geometry_ratios AS g ON g.image_id = i.id
WHERE g.image_id IS NULL
   OR (i.landmark_ok = 1 AND (g.landmarks_json IS NULL OR JSON_TYPE(g.landmarks_json) <> 'OBJECT'
                            OR JSON_LENGTH(g.landmarks_json) = 0))
   OR (i.landmark_ok = 0 AND g.landmarks_json IS NOT NULL);

-- Compare fingerprints across rebuilds. The session limit fits 1500 SHA-256 hex digests.
SET SESSION group_concat_max_len = 1048576;
SELECT group_name,
       SHA2(GROUP_CONCAT(SHA2(CONCAT(image_id, ':', dim, ':', SHA2(vector, 256)), 256)
                         ORDER BY image_id SEPARATOR ''), 256) AS sha256
FROM features GROUP BY group_name ORDER BY group_name;

SELECT SHA2(GROUP_CONCAT(
    SHA2(CAST(JSON_ARRAY(i.id, i.filename, i.path, i.width, i.height, i.landmark_ok,
                        g.r1, g.r2, g.r3, g.r4, g.r5, g.landmarks_json) AS CHAR), 256)
    ORDER BY i.id SEPARATOR ''), 256) AS image_geometry_sha256
FROM images AS i JOIN geometry_ratios AS g ON i.id = g.image_id;

SET SESSION information_schema_stats_expiry = 0;
SELECT TABLE_NAME AS table_name, DATA_LENGTH AS data_bytes, INDEX_LENGTH AS index_bytes,
       DATA_LENGTH + INDEX_LENGTH AS allocated_bytes
FROM information_schema.TABLES
WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE' ORDER BY TABLE_NAME;

SELECT COALESCE(SUM(DATA_LENGTH + INDEX_LENGTH), 0) AS database_estimated_data_index_bytes
FROM information_schema.TABLES
WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE';

-- Physical allocation for file-per-table tablespaces of cbir_faces.
SELECT NAME AS tablespace_name, FILE_SIZE AS file_bytes, ALLOCATED_SIZE AS disk_bytes
FROM information_schema.INNODB_TABLESPACES
WHERE SUBSTRING_INDEX(NAME, '/', 1) = DATABASE()
ORDER BY NAME;

SELECT COALESCE(SUM(ALLOCATED_SIZE), 0) AS database_tablespace_disk_bytes
FROM information_schema.INNODB_TABLESPACES
WHERE SUBSTRING_INDEX(NAME, '/', 1) = DATABASE();
