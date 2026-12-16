# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
import pytest

from pyiceberg.table import Table
from pyiceberg.table.refs import MAIN_BRANCH
from pyiceberg.table.snapshots import Operation, Snapshot, SnapshotLogEntry, Summary
from pyiceberg.table.update import (
    AddSnapshotUpdate,
    SetPropertiesUpdate,
    SetSnapshotRefUpdate,
    update_table_metadata,
)


def _make_snapshot(
    snapshot_id: int,
    parent_snapshot_id: int | None,
    sequence_number: int,
    timestamp_ms: int,
    manifest_list: str,
) -> Snapshot:
    return Snapshot(
        snapshot_id=snapshot_id,
        parent_snapshot_id=parent_snapshot_id,
        sequence_number=sequence_number,
        timestamp_ms=timestamp_ms,
        manifest_list=manifest_list,
        summary=Summary(Operation.APPEND),
        schema_id=1,
    )


def test_update_metadata_rejects_snapshot_log_backward_over_tolerance(table_v2: Table) -> None:
    metadata = table_v2.metadata
    t1 = metadata.last_updated_ms + 100_000
    snap1 = _make_snapshot(25, metadata.current_snapshot_id, metadata.last_sequence_number + 1, t1, "s3:/a/b/c.avro")
    m1 = update_table_metadata(
        metadata,
        (
            AddSnapshotUpdate(snapshot=snap1),
            SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=25),
        ),
    )

    for delta_ms in (-61_000, -60_001):
        stale_snap = _make_snapshot(26, 25, m1.last_sequence_number + 1, t1 + delta_ms, "s3:/a/b/d.avro")
        with pytest.raises(
            ValueError,
            match=f"Snapshot log timestamp {t1 + delta_ms} precedes previous entry {t1} by more than 60000 ms",
        ):
            update_table_metadata(
                m1,
                (
                    AddSnapshotUpdate(snapshot=stale_snap),
                    SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=26),
                ),
            )

    # An intermediate stale snapshot replaced in the same transaction is dropped before validation
    intermediate_stale = _make_snapshot(27, 25, m1.last_sequence_number + 1, t1 - 61_000, "s3:/a/b/e.avro")
    final_valid = _make_snapshot(28, 27, m1.last_sequence_number + 2, t1 + 1_000, "s3:/a/b/f.avro")
    m2 = update_table_metadata(
        m1,
        (
            AddSnapshotUpdate(snapshot=intermediate_stale),
            SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=27),
            AddSnapshotUpdate(snapshot=final_valid),
            SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=28),
        ),
    )
    assert m2.snapshot_log[-1] == SnapshotLogEntry(snapshot_id=28, timestamp_ms=t1 + 1_000)

    # An intermediate valid snapshot cannot hide a final stale snapshot in the same transaction
    intermediate_valid = _make_snapshot(29, 25, m1.last_sequence_number + 1, t1 + 1_000, "s3:/a/b/g.avro")
    final_stale = _make_snapshot(30, 29, m1.last_sequence_number + 2, t1 - 61_000, "s3:/a/b/h.avro")
    with pytest.raises(
        ValueError,
        match=f"Snapshot log timestamp {t1 - 61_000} precedes previous entry {t1} by more than 60000 ms",
    ):
        update_table_metadata(
            m1,
            (
                AddSnapshotUpdate(snapshot=intermediate_valid),
                SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=29),
                AddSnapshotUpdate(snapshot=final_stale),
                SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=30),
            ),
        )


def test_update_metadata_allows_snapshot_log_within_tolerance(table_v2: Table) -> None:
    metadata = table_v2.metadata
    t1 = metadata.last_updated_ms + 100_000
    snap1 = _make_snapshot(25, metadata.current_snapshot_id, metadata.last_sequence_number + 1, t1, "s3:/a/b/c.avro")
    m1 = update_table_metadata(
        metadata,
        (
            AddSnapshotUpdate(snapshot=snap1),
            SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=25),
        ),
    )

    t2 = t1 - 60_000
    snap2 = _make_snapshot(26, 25, m1.last_sequence_number + 1, t2, "s3:/a/b/d.avro")
    m2 = update_table_metadata(
        m1,
        (
            AddSnapshotUpdate(snapshot=snap2),
            SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=26),
        ),
    )
    assert m2.snapshot_log[-1] == SnapshotLogEntry(snapshot_id=26, timestamp_ms=t2)
    assert m2.last_updated_ms > m1.last_updated_ms


def test_update_metadata_snapshot_log_preserves_branch_updates_and_rollbacks(table_v2: Table) -> None:
    metadata = table_v2.metadata
    prior_snapshot_id = metadata.current_snapshot_id
    assert prior_snapshot_id is not None

    t1 = metadata.last_updated_ms + 100_000
    main_snap = _make_snapshot(25, prior_snapshot_id, metadata.last_sequence_number + 1, t1, "s3:/a/b/c.avro")
    m1 = update_table_metadata(
        metadata,
        (
            AddSnapshotUpdate(snapshot=main_snap),
            SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=25),
        ),
    )

    # Branch-only updates with older timestamps do not append to snapshot_log
    branch_snap = _make_snapshot(26, 25, m1.last_sequence_number + 1, t1 - 120_000, "s3:/a/b/d.avro")
    m_branch = update_table_metadata(
        m1,
        (
            AddSnapshotUpdate(snapshot=branch_snap),
            SetSnapshotRefUpdate(ref_name="feature", type="branch", snapshot_id=26),
        ),
    )
    assert m_branch.snapshot_log == m1.snapshot_log
    assert m_branch.refs["feature"].snapshot_id == 26

    # Rollback to an existing snapshot uses current timestamp and succeeds
    m_rollback = update_table_metadata(
        m1,
        (SetSnapshotRefUpdate(ref_name=MAIN_BRANCH, type="branch", snapshot_id=prior_snapshot_id),),
    )
    assert m_rollback.current_snapshot_id == prior_snapshot_id
    assert m_rollback.snapshot_log[-1].snapshot_id == prior_snapshot_id
    assert m_rollback.snapshot_log[-1].timestamp_ms >= t1

    # Non-main-branch updates on metadata with existing skewed history are not blocked
    skewed = m1.model_copy(
        update={
            "snapshot_log": [
                SnapshotLogEntry(snapshot_id=prior_snapshot_id, timestamp_ms=t1),
                SnapshotLogEntry(snapshot_id=25, timestamp_ms=t1 - 120_000),
            ]
        }
    )
    m_props = update_table_metadata(skewed, (SetPropertiesUpdate(updates={"test": "value"}),))
    assert m_props.properties["test"] == "value"
