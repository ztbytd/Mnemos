#!/usr/bin/env bash
# Mnemos 健康检查脚本
# 用于快速诊断系统状态

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 配置
API_URL="${API_URL:-http://localhost:8000}"
TIMEOUT=5

# 打印标题
print_header() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}  Mnemos 系统健康检查${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
}

# 检查命令是否存在
check_command() {
    if ! command -v $1 &> /dev/null; then
        echo -e "${RED}✗${NC} $1 未安装"
        return 1
    fi
    return 0
}

# 检查 Docker 服务
check_docker_services() {
    echo -e "${BLUE}[1] Docker 服务状态${NC}"

    if ! docker compose version &> /dev/null; then
        echo -e "${RED}  请先安装 Docker Compose 插件${NC}"
        return 1
    fi

    # 检查各个服务
    services=("postgres" "redis" "api" "worker")
    all_running=true

    for service in "${services[@]}"; do
        status=$(docker compose ps -q $service 2>/dev/null)
        if [ -z "$status" ]; then
            echo -e "${RED}  ✗ $service: 未运行${NC}"
            all_running=false
        else
            running=$(docker inspect -f '{{.State.Running}}' $(docker compose ps -q $service) 2>/dev/null)
            if [ "$running" = "true" ]; then
                echo -e "${GREEN}  ✓ $service: 运行中${NC}"
            else
                echo -e "${RED}  ✗ $service: 已停止${NC}"
                all_running=false
            fi
        fi
    done

    if [ "$all_running" = false ]; then
        echo ""
        echo -e "${YELLOW}  提示: 运行 'docker compose up -d' 启动服务${NC}"
        return 1
    fi

    return 0
}

# 检查 API 健康状态
check_api_health() {
    echo ""
    echo -e "${BLUE}[2] API 服务健康检查${NC}"

    if ! check_command "curl"; then
        echo -e "${RED}  curl 未安装${NC}"
        return 1
    fi

    response=$(curl -s -w "\n%{http_code}" --connect-timeout $TIMEOUT "$API_URL/health" 2>/dev/null)
    http_code=$(echo "$response" | tail -n1)
    body=$(echo "$response" | head -n-1)

    if [ "$http_code" = "200" ]; then
        echo -e "${GREEN}  ✓ API 服务: 正常 (HTTP $http_code)${NC}"

        # 解析 JSON 响应
        if command -v jq &> /dev/null; then
            status=$(echo "$body" | jq -r '.status' 2>/dev/null)
            echo -e "    状态: $status"
        fi
        return 0
    else
        echo -e "${RED}  ✗ API 服务: 异常 (HTTP $http_code)${NC}"
        echo -e "${YELLOW}    URL: $API_URL/health${NC}"
        return 1
    fi
}

# 检查数据库连接
check_database() {
    echo ""
    echo -e "${BLUE}[3] 数据库连接检查${NC}"

    # 检查 PostgreSQL
    if docker compose exec -T postgres pg_isready -U mnemos &> /dev/null; then
        echo -e "${GREEN}  ✓ PostgreSQL: 连接正常${NC}"

        # 检查数据库大小
        db_size=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT pg_size_pretty(pg_database_size('mnemos'));" 2>/dev/null | xargs)
        echo -e "    数据库大小: $db_size"

        # 检查表
        table_count=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT count(*) FROM information_schema.tables WHERE table_schema='public';" 2>/dev/null | xargs)
        echo -e "    表数量: $table_count"

        return 0
    else
        echo -e "${RED}  ✗ PostgreSQL: 连接失败${NC}"
        return 1
    fi
}

# 检查 Redis 连接
check_redis() {
    echo ""
    echo -e "${BLUE}[4] Redis 连接检查${NC}"

    if docker compose exec -T redis redis-cli ping &> /dev/null; then
        echo -e "${GREEN}  ✓ Redis: 连接正常${NC}"

        # 检查队列长度
        queue_length=$(docker compose exec -T redis redis-cli llen celery 2>/dev/null)
        echo -e "    Celery 队列长度: $queue_length"

        return 0
    else
        echo -e "${RED}  ✗ Redis: 连接失败${NC}"
        return 1
    fi
}

# 检查 Celery Worker
check_celery() {
    echo ""
    echo -e "${BLUE}[5] Celery Worker 检查${NC}"

    # 检查 Worker 进程
    worker_running=$(docker compose exec -T worker ps aux | grep -c "celery worker" 2>/dev/null || echo "0")

    if [ "$worker_running" -gt 0 ]; then
        echo -e "${GREEN}  ✓ Celery Worker: 运行中${NC}"
        return 0
    else
        echo -e "${RED}  ✗ Celery Worker: 未运行${NC}"
        return 1
    fi
}

# 检查数据统计
check_data_stats() {
    echo ""
    echo -e "${BLUE}[6] 数据统计${NC}"

    # L0 原始事件
    raw_events=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT count(*) FROM raw_events;" 2>/dev/null | xargs)
    echo -e "  L0 原始事件: $raw_events"

    # L1 结构化记忆
    structured_memories=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT count(*) FROM structured_memories;" 2>/dev/null | xargs)
    valid_memories=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT count(*) FROM structured_memories WHERE valid_to IS NULL;" 2>/dev/null | xargs)
    echo -e "  L1 结构化记忆: $structured_memories (有效: $valid_memories)"

    # L2 向量记忆
    vector_memories=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT count(*) FROM vector_memories;" 2>/dev/null | xargs)
    echo -e "  L2 向量记忆: $vector_memories"

    # 抽取队列
    pending_tasks=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT count(*) FROM extraction_queue WHERE status='pending';" 2>/dev/null | xargs)
    failed_tasks=$(docker compose exec -T postgres psql -U mnemos -d mnemos -t -c "SELECT count(*) FROM extraction_queue WHERE status='failed';" 2>/dev/null | xargs)
    echo -e "  抽取队列: pending=$pending_tasks, failed=$failed_tasks"
}

# 性能快速测试
check_performance() {
    echo ""
    echo -e "${BLUE}[7] 性能快速测试${NC}"

    if ! check_command "curl"; then
        echo -e "${RED}  curl 未安装，跳过性能测试${NC}"
        return 1
    fi

    # 测试健康检查延迟
    echo -e "  测试 /health 端点延迟..."
    total_time=0
    iterations=5

    for i in $(seq 1 $iterations); do
        time_taken=$(curl -o /dev/null -s -w '%{time_total}' --connect-timeout $TIMEOUT "$API_URL/health" 2>/dev/null)
        total_time=$(echo "$total_time + $time_taken" | bc)
    done

    avg_time=$(echo "scale=3; $total_time / $iterations" | bc)
    avg_ms=$(echo "$avg_time * 1000" | bc | cut -d'.' -f1)

    if [ "$avg_ms" -lt 100 ]; then
        echo -e "${GREEN}  ✓ 平均响应时间: ${avg_ms}ms (优秀)${NC}"
    elif [ "$avg_ms" -lt 500 ]; then
        echo -e "${YELLOW}  ⚠ 平均响应时间: ${avg_ms}ms (良好)${NC}"
    else
        echo -e "${RED}  ✗ 平均响应时间: ${avg_ms}ms (需优化)${NC}"
    fi
}

# 总结
print_summary() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}  检查完成${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""

    if [ $1 -eq 0 ]; then
        echo -e "${GREEN}✓ 所有检查通过，系统运行正常${NC}"
        echo ""
        echo -e "${BLUE}下一步:${NC}"
        echo -e "  • 访问 API 文档: ${API_URL}/docs"
        echo -e "  • 使用与部署: docs/GETTING_STARTED.md"
        echo -e "  • 隔离测试: docker compose --profile test run --build --rm test"
    else
        echo -e "${YELLOW}⚠ 部分检查失败，请查看上述错误信息${NC}"
        echo ""
        echo -e "${BLUE}常见解决方案:${NC}"
        echo -e "  • 启动服务: docker compose up -d"
        echo -e "  • 查看日志: docker compose logs"
        echo -e "  • 重启服务: docker compose restart"
        echo -e "  • 重新创建服务: docker compose down && docker compose up -d"
    fi

    echo ""
}

# 主函数
main() {
    print_header

    failed=0

    check_docker_services || failed=1
    check_api_health || failed=1
    check_database || failed=1
    check_redis || failed=1
    check_celery || failed=1
    check_data_stats
    check_performance

    print_summary $failed

    exit $failed
}

# 运行
main
