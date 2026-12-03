USE cbir_faces;

CREATE TABLE IF NOT EXISTS images (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    filename VARCHAR(255) NOT NULL,
    path VARCHAR(1024) NOT NULL,
    width SMALLINT UNSIGNED NOT NULL,
    height SMALLINT UNSIGNED NOT NULL,
    landmark_ok TINYINT UNSIGNED NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_images_filename (filename),
    CHECK (width > 0 AND height > 0 AND landmark_ok IN (0, 1))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS features (
    image_id BIGINT UNSIGNED NOT NULL,
    group_name ENUM('color','texture','shape','geometry') NOT NULL,
    dim SMALLINT UNSIGNED NOT NULL,
    vector MEDIUMBLOB NOT NULL,
    PRIMARY KEY (image_id, group_name),
    KEY ix_features_group_image (group_name, image_id),
    CONSTRAINT fk_features_image FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE,
    CHECK (dim > 0 AND OCTET_LENGTH(vector) = dim * 4)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS features_norm (
    image_id BIGINT UNSIGNED NOT NULL,
    group_name ENUM('color','texture','shape','geometry') NOT NULL,
    vector MEDIUMBLOB NOT NULL,
    PRIMARY KEY (image_id, group_name),
    KEY ix_features_norm_group_image (group_name, image_id),
    CONSTRAINT fk_features_norm_raw FOREIGN KEY (image_id, group_name)
        REFERENCES features(image_id, group_name) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS geometry_ratios (
    image_id BIGINT UNSIGNED NOT NULL,
    r1 FLOAT NOT NULL,
    r2 FLOAT NOT NULL,
    r3 FLOAT NOT NULL,
    r4 FLOAT NOT NULL,
    r5 FLOAT NOT NULL,
    landmarks_json JSON NULL,
    PRIMARY KEY (image_id),
    CONSTRAINT fk_geometry_image FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS norm_stats (
    group_name ENUM('color','texture','shape','geometry') NOT NULL,
    dim_index SMALLINT UNSIGNED NOT NULL,
    min_val FLOAT NOT NULL,
    max_val FLOAT NOT NULL,
    PRIMARY KEY (group_name, dim_index),
    CHECK (min_val <= max_val)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS feature_meta (
    group_name ENUM('color','texture','shape','geometry') NOT NULL,
    sub_feature VARCHAR(32) NOT NULL,
    start_idx SMALLINT UNSIGNED NOT NULL,
    end_idx SMALLINT UNSIGNED NOT NULL,
    description VARCHAR(255) NOT NULL,
    PRIMARY KEY (group_name, sub_feature),
    UNIQUE KEY uq_feature_meta_start (group_name, start_idx),
    CHECK (start_idx <= end_idx)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS query_log (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    query_path VARCHAR(1024) NOT NULL,
    ts DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    top5_json JSON NOT NULL,
    d_total_json JSON NOT NULL,
    PRIMARY KEY (id),
    KEY ix_query_log_ts (ts)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Dải chỉ số bắt đầu từ 0 và bao gồm cả hai đầu.
INSERT INTO feature_meta (group_name, sub_feature, start_idx, end_idx, description) VALUES
    ('color', 'RGB',        0,   47, 'Histogram 16 bin theo thứ tự R, G, B'),
    ('color', 'HSV',       48,   95, 'Histogram 16 bin theo thứ tự H, S, V'),
    ('texture', 'LBP',      0,  235, '59 bin nri_uniform theo 4 ô'),
    ('texture', 'Gabor',  236,  259, 'Mean, std, energy cho mỗi bộ lọc'),
    ('shape', 'EdgeHist',   0,  127, 'Histogram 8 hướng theo 16 ô'),
    ('shape', 'HOG',      128, 1423, 'HOG 9 hướng, block 2 x 2 cell, chuẩn L2-Hys'),
    ('geometry', 'R1',      0,    0, 'W_f / H_f'),
    ('geometry', 'R2',      1,    1, 'D_eyes / W_f'),
    ('geometry', 'R3',      2,    2, 'W_m / W_f'),
    ('geometry', 'R4',      3,    3, 'H_n / H_f'),
    ('geometry', 'R5',      4,    4, 'A_eyes / A_f')
AS incoming
ON DUPLICATE KEY UPDATE
    start_idx = incoming.start_idx, end_idx = incoming.end_idx, description = incoming.description;
