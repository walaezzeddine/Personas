"""
Stats and analytics endpoints.
Routes: /api/stats, /api/analytics
"""

from fastapi import APIRouter

from ..deps import db

router = APIRouter()


@router.get("/api/stats")
def get_stats():
    """Get dashboard statistics."""
    print("\n🔍 Fetching stats from database...")
    stats = db.get_stats()
    print(f"✅ Stats retrieved: {stats}")

    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            COUNT(CASE WHEN status = 'success' THEN 1 END) as success,
            COUNT(*) as total
        FROM test_runs
        """
    )
    row = cursor.fetchone()
    success_rate = (row[0] / row[1] * 100) if row[1] > 0 else 0

    cursor.execute(
        """
        SELECT w.type, COUNT(p.id) as count
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        GROUP BY w.type
        """
    )
    personas_by_type = [{"type": row[0], "count": row[1]} for row in cursor.fetchall()]

    cursor.execute("SELECT COUNT(*) FROM playwright_test_executions")
    playwright_executions = int(cursor.fetchone()[0] or 0)

    cursor.execute(
        """
        SELECT 'persona' as type, nom as title, created_at as timestamp
        FROM personas
        UNION ALL
        SELECT 'website' as type, domain as title, created_at as timestamp
        FROM websites
        UNION ALL
        SELECT 'analysis' as type, 'Analysis for ' || website_id as title, analyzed_at as timestamp
        FROM website_analyses
        ORDER BY timestamp DESC
        LIMIT 10
        """
    )
    recent_activity = [{"type": row[0], "title": row[1], "timestamp": row[2]} for row in cursor.fetchall()]

    conn.close()

    return {
        "websites": stats["websites"],
        "personas": stats["personas"],
        "test_runs": stats["test_runs"],
        "playwright_executions": playwright_executions,
        "success_rate": round(success_rate, 1),
        "personas_by_type": personas_by_type,
        "recent_activity": recent_activity,
    }


@router.get("/api/analytics")
def get_analytics():
    """Get analytics data."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT w.domain, COUNT(p.id) as count
        FROM websites w
        LEFT JOIN personas p ON w.id = p.website_id
        GROUP BY w.id
        ORDER BY count DESC
        """
    )
    personas_per_website = [{"website": r[0], "count": r[1]} for r in cursor.fetchall()]

    cursor.execute(
        """
        SELECT device, COUNT(*) as count
        FROM personas
        GROUP BY device
        """
    )
    personas_by_device = [{"device": r[0], "count": r[1]} for r in cursor.fetchall()]

    cursor.execute(
        """
        SELECT vitesse, COUNT(*) as count
        FROM personas
        GROUP BY vitesse
        """
    )
    personas_by_speed = [{"speed": r[0], "count": r[1]} for r in cursor.fetchall()]

    cursor.execute(
        """
        SELECT DATE(created_at) as date, SUM(personas_generated) as count
        FROM generation_sessions
        GROUP BY DATE(created_at)
        ORDER BY date
        """
    )
    generation_over_time = [{"date": r[0], "count": r[1]} for r in cursor.fetchall()]

    conn.close()

    return {
        "personas_per_website": personas_per_website,
        "personas_by_device": personas_by_device,
        "personas_by_speed": personas_by_speed,
        "generation_over_time": generation_over_time,
    }
