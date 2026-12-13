"""The website embed: its settings by site key, and the builder's routes for an agent's websites.

    GET    /api/embed/config?key=<site key>               {agent_id, name, title, channels, voice, page_tokens}
    GET    /api/flows/builder/agents/{agent_id}/sites      the websites the agent is embedded in
    POST   /api/flows/builder/agents/{agent_id}/sites      {title, origins} -> a new site with a fresh key
    PUT    /api/flows/builder/sites/{key}                  {title, origins}
    DELETE /api/flows/builder/sites/{key}

A website adds one script tag (web/embed/duet-embed.js) with ``data-site-key``. The key names a site
(sites.py: which flow agent, the panel's title, the origins allowed to use it; empty origins allow any,
for local demos). The embed then runs the agent through the existing paths: chat over /api/flows
(chat_api.py), voice over /api/offer?flow= with the call's page socket (voice/call.py). Those paths still
take any agent id, so a public deployment must also scope sessions to the key's agent.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from . import page
from . import store as agent_store
from .flow_config import ID_RE
from .sites import SiteStore, UnknownSite, default_sites

router = APIRouter(prefix="/api/embed", tags=["embed"])
builder_router = APIRouter(prefix="/api/flows/builder", tags=["flows-builder"])

MAX_ORIGINS = 20


def get_sites() -> SiteStore:
    return default_sites()


def site_for(key: str, origin: str | None, sites: SiteStore) -> dict:
    """The site a key names, if the request's origin may use it. Raises HTTPException."""
    try:
        site = sites.get(key) if key else None
    except UnknownSite:
        site = None
    if not site:
        raise HTTPException(404, "unknown site key")
    if site["origins"] and origin and origin not in site["origins"]:
        raise HTTPException(403, "this site key is not for this website")
    return site


@router.get("/config")
async def config(key: str, request: Request, sites: SiteStore = Depends(get_sites)):
    site = site_for(key, request.headers.get("origin"), sites)
    try:
        agent = agent_store.load_agent(site["agent_id"])
    except LookupError:
        raise HTTPException(404, "the site's agent was not found")
    return {"agent_id": agent["id"], "name": agent["name"], "title": site["title"] or agent["name"],
            "channels": agent["channels"],
            "voice": "voice" in agent["channels"] and bool(agent["screen"]), "page_tokens": page.TOKEN_BUDGET}


# ---- the builder's Website panel ------------------------------------------------------------------------

class SiteBody(BaseModel):
    title: str = Field("", max_length=120)
    origins: list[str] = Field(default_factory=list, max_length=MAX_ORIGINS)


def _check_origins(origins: list[str]) -> None:
    bad = [o for o in origins if o.strip() and not o.strip().startswith(("https://", "http://"))]
    if bad:
        raise HTTPException(400, f"An origin starts with https:// (or http:// for local testing): {', '.join(bad)}")


@builder_router.get("/agents/{agent_id}/sites")
async def agent_sites(agent_id: str, sites: SiteStore = Depends(get_sites)):
    return {"sites": sites.for_agent(agent_id)}


@builder_router.post("/agents/{agent_id}/sites", status_code=201)
async def add_site(agent_id: str, body: SiteBody, sites: SiteStore = Depends(get_sites)):
    if not ID_RE.match(agent_id) or not agent_store.default_store().exists(agent_id):
        raise HTTPException(404, f"There is no agent called {agent_id}.")
    _check_origins(body.origins)
    return sites.create(agent_id, body.title, body.origins)


@builder_router.put("/sites/{key}")
async def edit_site(key: str, body: SiteBody, sites: SiteStore = Depends(get_sites)):
    _check_origins(body.origins)
    try:
        return sites.update(key, body.title, body.origins)
    except UnknownSite:
        raise HTTPException(404, "unknown site key")


@builder_router.delete("/sites/{key}", status_code=204)
async def remove_site(key: str, sites: SiteStore = Depends(get_sites)):
    try:
        sites.delete(key)
    except UnknownSite:
        raise HTTPException(404, "unknown site key")
