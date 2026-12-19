"""Add GCS object references and anonymous session ownership."""
import sqlalchemy as sa
from alembic import op

revision = "0003_storage_sessions"
down_revision = "0002_foundation_schemas"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("scope", sa.String(64), nullable=False, server_default="legacy"))
    op.add_column("documents", sa.Column("object_name", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("object_generation", sa.String(32), nullable=True))
    op.add_column("documents", sa.Column("queued_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_documents_scope", "documents", ["scope"])
    op.create_table(
        "browser_sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("last_active", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_browser_sessions_last_active", "browser_sessions", ["last_active"])


def downgrade() -> None:
    op.drop_index("ix_browser_sessions_last_active", table_name="browser_sessions")
    op.drop_table("browser_sessions")
    op.drop_index("ix_documents_scope", table_name="documents")
    op.drop_column("documents", "queued_at")
    op.drop_column("documents", "object_generation")
    op.drop_column("documents", "object_name")
    op.drop_column("documents", "scope")
