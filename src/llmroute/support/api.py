"""HTTP routes for the support agent: the customer's chat and the team's inbox."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .agent import MAX_TEXT, SupportAgent


class CustomerMessage(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT, pattern=r"\S")
    conversation_id: str | None = None


class PersonReply(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT, pattern=r"\S")


class StatusChange(BaseModel):
    status: str = Field(pattern="^(agent|waiting|closed)$")


def support_router(agent: Callable[[], SupportAgent], auth: Callable[..., None]) -> APIRouter:
    r = APIRouter(prefix="/support", dependencies=[Depends(auth)])

    def load(cid: str) -> dict[str, Any]:
        convo = agent().store.get(cid)
        if convo is None:
            raise HTTPException(404, "No such conversation.")
        return convo

    @r.post("/messages")
    async def customer_message(body: CustomerMessage) -> dict[str, Any]:
        if body.conversation_id:
            load(body.conversation_id)
        return await agent().message(body.text, body.conversation_id)

    @r.get("/conversations")
    async def conversations() -> list[dict[str, Any]]:
        return agent().store.list()

    @r.get("/conversations/{cid}")
    async def conversation(cid: str) -> dict[str, Any]:
        return load(cid)

    @r.post("/conversations/{cid}/reply")
    async def reply(cid: str, body: PersonReply) -> dict[str, Any]:
        """A person answers. The agent stays quiet until they hand the conversation back."""
        if load(cid)["status"] != "waiting":
            agent().store.set_status(cid, "waiting", "A person joined the conversation.")
        agent().store.add(cid, "person", body.text.strip())
        return load(cid)

    @r.post("/conversations/{cid}/status")
    async def status(cid: str, body: StatusChange) -> dict[str, Any]:
        reason = "A person joined the conversation." if body.status == "waiting" else None
        load(cid)
        agent().store.set_status(cid, body.status, reason)
        return load(cid)

    @r.get("/stats")
    async def stats() -> dict[str, Any]:
        return {**agent().store.stats(), "shop": agent().config.support.shop,
                "refund_limit_usd": agent().config.support.refund_limit_usd}

    return r
