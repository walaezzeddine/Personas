"""
Website CRUD endpoints.
Routes: /api/websites*
"""

from fastapi import APIRouter, HTTPException

from ..deps import db
from ..schemas import DeleteWebsiteRequest

router = APIRouter()


@router.get("/api/websites")
def get_websites():
    """Get all websites."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT w.id, w.url, w.domain, w.type, w.description, w.created_at,
               COUNT(DISTINCT p.id) as persona_count,
               COUNT(DISTINCT a.id) as analysis_count
        FROM websites w
        LEFT JOIN personas p ON w.id = p.website_id
        LEFT JOIN website_analyses a ON w.id = a.website_id
        GROUP BY w.id
        ORDER BY w.created_at DESC
        """
    )

    websites = []
    for row in cursor.fetchall():
        websites.append(
            {
                "id": row[0],
                "url": row[1],
                "domain": row[2],
                "type": row[3],
                "description": row[4],
                "created_at": row[5],
                "persona_count": row[6],
                "analysis_count": row[7],
            }
        )

    conn.close()
    return websites


@router.get("/api/websites/{website_id}")
def get_website(website_id: str):
    """Get website details."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM websites WHERE id = ?", (website_id,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Website not found")

    website = {
        "id": row[0],
        "url": row[1],
        "domain": row[2],
        "type": row[3],
        "description": row[4],
        "created_at": row[5],
    }

    cursor.execute(
        """
        SELECT id, description, llm_provider, llm_model, analyzed_at
        FROM website_analyses WHERE website_id = ?
        ORDER BY analyzed_at DESC
        """,
        (website_id,),
    )
    website["analyses"] = [
        {"id": r[0], "description": r[1], "provider": r[2], "model": r[3], "date": r[4]}
        for r in cursor.fetchall()
    ]

    cursor.execute(
        """
        SELECT id, nom, type_persona, device, vitesse, objectif
        FROM personas WHERE website_id = ?
        """,
        (website_id,),
    )
    website["personas"] = [
        {"id": r[0], "name": r[1], "type": r[2], "device": r[3], "speed": r[4], "objective": r[5]}
        for r in cursor.fetchall()
    ]

    conn.close()
    return website


@router.delete("/api/websites")
def delete_website(payload: DeleteWebsiteRequest):
    """Delete a website and its related data."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM personas WHERE website_id = ?", (payload.id,))
    cursor.execute("DELETE FROM website_analyses WHERE website_id = ?", (payload.id,))
    cursor.execute("DELETE FROM generation_sessions WHERE website_id = ?", (payload.id,))
    cursor.execute("DELETE FROM websites WHERE id = ?", (payload.id,))

    conn.commit()
    conn.close()

    return {"success": True}
