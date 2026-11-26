from datetime import datetime

from sqlalchemy import JSON, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, new_id, utcnow


class Supplement(Base):
    """Merged supplementary readings and rejudged rows for one reel.

    A row per (run, reel) doubles as the lock unit, so a reel stuck in
    rejudgment never blocks supplements for other reels.
    """

    __tablename__ = "supplements"
    __table_args__ = (UniqueConstraint("run_id", "reel", name="one_supplement_per_reel"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), index=True)
    reel: Mapped[str] = mapped_column(String(120))
    readings: Mapped[dict] = mapped_column(JSON, default=dict)
    rows: Mapped[dict] = mapped_column(JSON, default=dict)
    digests: Mapped[list] = mapped_column(JSON, default=list)
    revision: Mapped[int] = mapped_column(default=0)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
