-- 初始化 pgvector 扩展
-- 此脚本在数据库首次创建时自动执行

-- 创建 pgvector 扩展
CREATE EXTENSION IF NOT EXISTS vector;

-- 验证扩展安装
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_extension WHERE extname = 'vector'
    ) THEN
        RAISE EXCEPTION 'pgvector extension installation failed';
    END IF;

    RAISE NOTICE 'pgvector extension installed successfully';
END $$;

-- 创建测试表验证向量功能
CREATE TEMP TABLE vector_test (
    id SERIAL PRIMARY KEY,
    embedding vector(3),
    half_embedding halfvec(3)
);

-- 插入测试数据
INSERT INTO vector_test (embedding, half_embedding) VALUES ('[1,2,3]', '[1,2,3]');

-- 测试向量相似度查询
DO $$
DECLARE
    test_result vector(3);
BEGIN
    SELECT embedding INTO test_result FROM vector_test LIMIT 1;
    IF test_result IS NULL THEN
        RAISE EXCEPTION 'Vector functionality test failed';
    END IF;
    RAISE NOTICE 'Vector functionality test passed';
END $$;

-- 清理测试表
DROP TABLE IF EXISTS vector_test;

DO $$
BEGIN
    RAISE NOTICE 'Database initialization completed successfully';
END $$;
