"""Firing crons: claim the enabled crons whose next time has passed, start a run for each, move each on.

A claim holds a cron for five minutes (``claimed_until``), so
instances polling together fire it once and a slow firing does not race the
next tick. Claims are taken and judged by the database's clock, which every
instance shares. Firing is at least once: an instance that dies between starting
the run and moving the cron on leaves the claim to expire, and the cron fires again.
"""

import contextlib
from datetime import UTC, datetime, timedelta

import structlog
from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from zorvex_api.core.orm import Cron as CronORM
from zorvex_api.core.orm import get_session_maker
from zorvex_api.models import Run, RunCreate, User
from zorvex_api.services.cron_service import next_run_date
from zorvex_api.services.periodic import PeriodicTask
from zorvex_api.services.run_preparation import Launch, prepare_run, prepare_stateless_run

logger = structlog.getLogger(__name__)

_POLL_SECONDS = 5
_CLAIM = timedelta(minutes=5)


async def start_cron_run(session: AsyncSession, cron: CronORM) -> Run:
    """Create one run from the cron's payload, on the cron's thread or on a new one, as the cron's principal.

    The principal is the user who last saved the cron, and the run acts as they
    do through the API: their store namespaces, the attributes ``store.scopes``
    reads, their permissions. Saving the cron authorized its runs, so they are
    not authorized again. Each run carries the cron's metadata, as the SDK
    documents, and so does a new thread: what the ``crons.create`` handler added
    there, such as the key its filters match, keeps the thread visible to its user.
    A new thread is deleted once the run has finished, unless the cron keeps it.
    """
    user = User.model_validate(cron.principal)
    launch = Launch(cron_id=cron.cron_id)
    fields = {"assistant_id": cron.assistant_id, **cron.payload, "metadata": cron.metadata_dict}
    if cron.thread_id is not None:
        return await prepare_run(
            session, cron.thread_id, RunCreate.model_validate(fields), user, authorize=None, launch=launch
        )
    request = RunCreate.model_validate({**fields, "on_completion": cron.on_run_completed or "delete"})
    return await prepare_stateless_run(session, request, user, authorize=None, launch=launch)


async def _claim_due(now: datetime) -> list[CronORM]:
    """Claim the enabled crons whose next time has passed and that nobody holds, the most overdue first.

    SKIP LOCKED gives instances polling together disjoint claims.
    """
    async with get_session_maker()() as session:
        due = await session.scalars(
            select(CronORM.cron_id)
            .where(
                CronORM.enabled.is_(True),
                CronORM.next_run_date <= now,
                CronORM.claimed_until.is_(None) | (CronORM.claimed_until <= func.now()),
            )
            .order_by(CronORM.next_run_date.asc())
            .with_for_update(skip_locked=True)
        )
        cron_ids = list(due.all())
        claimed: list[CronORM] = []
        if cron_ids:
            claimed = list(
                await session.scalars(
                    update(CronORM)
                    .where(CronORM.cron_id.in_(cron_ids))
                    .values(claimed_until=func.now() + _CLAIM)
                    .returning(CronORM)
                )
            )
        await session.commit()
        return claimed


async def _advance(session: AsyncSession, cron: CronORM) -> None:
    """Move the cron to its next time and release its claim; past its end time, disable it instead."""
    now = datetime.now(UTC)
    if cron.end_time and now >= cron.end_time:
        values: dict[str, object] = {"enabled": False, "updated_at": now}
    else:
        values = {"next_run_date": next_run_date(cron.schedule, cron.timezone, now)}
    await session.execute(update(CronORM).where(CronORM.cron_id == cron.cron_id).values(claimed_until=None, **values))
    await session.commit()


async def _fire(session: AsyncSession, cron: CronORM) -> None:
    """Start the cron's run and move the cron on; a run that cannot start leaves the cron to the next tick."""
    try:
        run = await start_cron_run(session, cron)
    except HTTPException as exc:
        logger.error("Cron run creation failed", cron_id=cron.cron_id, status_code=exc.status_code, detail=exc.detail)
    except Exception:
        logger.exception("Cron run creation failed unexpectedly", cron_id=cron.cron_id)
    else:
        logger.info("Cron fired run", cron_id=cron.cron_id, run_id=run.run_id, thread_id=run.thread_id)
        await _advance(session, cron)
        return
    # The claim goes and next_run_date stays, so the next tick tries again.
    await session.rollback()
    await session.execute(update(CronORM).where(CronORM.cron_id == cron.cron_id).values(claimed_until=None))
    await session.commit()


class CronScheduler(PeriodicTask):
    """Fires the due crons every five seconds."""

    name = "cron scheduler"

    def interval(self) -> float:
        return _POLL_SECONDS

    async def tick(self) -> None:
        due = await _claim_due(datetime.now(UTC))
        if due:
            logger.info("Firing due crons", count=len(due))
        for cron in due:
            # A session each, so one cron's failed SQL cannot abort the others' transaction.
            async with get_session_maker()() as session:
                try:
                    await _fire(session, cron)
                except Exception:
                    logger.exception("Failed to fire cron job", cron_id=cron.cron_id)
                    with contextlib.suppress(Exception):
                        await session.rollback()


cron_scheduler = CronScheduler()
