"""Tests for plato-ml — the room/layer abstraction and the achievement loss function."""
import pytest

from rooms.layer import PLATOModel, Room, RoomState
from training.achievement_loss import AchievementLoss


@pytest.fixture
def loss_fn():
    return AchievementLoss()


def echo_transform(input_state, room_state):
    return RoomState(room_id="out", data={**input_state.data, "seen": True})


def test_room_state_update_records_history():
    state = RoomState(room_id="r1", data={"a": 1})
    state.update("b", 2)
    assert state.data == {"a": 1, "b": 2}
    assert state.history[0]["key"] == "b"
    assert state.history[0]["old"] is None
    assert state.history[0]["new"] == 2


def test_room_state_gradient_describes_changes():
    state = RoomState(room_id="r1")
    state.update("a", 1)
    state.update("a", 2)
    gradient = state.gradient()
    assert len(gradient) == 2
    assert "a" in gradient[0]["key"]


def test_room_forward_applies_transform():
    room = Room(room_id="entrance", transform=echo_transform)
    result = room.forward(RoomState(room_id="input", data={"x": 1}))
    assert result.data["seen"] is True
    assert result.data["x"] == 1


def test_room_forward_records_history():
    room = Room(room_id="entrance", transform=echo_transform)
    room.forward(RoomState(room_id="input", data={}))
    assert room.state.history[-1]["type"] == "room_forward"
    assert room.state.history[-1]["room"] == "entrance"


def test_room_describe():
    room = Room(room_id="entrance", transform=echo_transform)
    assert "entrance" in room.describe()


def test_model_add_and_connect():
    model = PLATOModel("fleet")
    model.add_room(Room(room_id="entrance", transform=echo_transform))
    model.add_room(Room(room_id="final", transform=echo_transform))
    model.connect("entrance", "final")
    assert model.connections["entrance"] == ["final"]


def test_model_forward_runs_connected_rooms():
    model = PLATOModel("fleet")
    model.add_room(Room(room_id="entrance", transform=echo_transform))
    model.add_room(Room(room_id="final", transform=echo_transform))
    model.connect("entrance", "final")
    result = model.forward(RoomState(room_id="input", data={"x": 1}))
    assert result.data["seen"] is True


def test_model_train_season_reports_results():
    model = PLATOModel("fleet")
    model.add_room(Room(room_id="entrance", transform=echo_transform))
    season = model.train_season([{"name": "ep1", "input": {"x": 1}, "expected": "room entrance transforms"}])
    assert season["episodes"] == 1
    assert season["results"][0]["episode"] == "ep1"
    assert season["results"][0]["output"]["seen"] is True
    assert 0.0 <= season["mean_achievement"] <= 1.0


def test_model_achievement_test_scores_overlap():
    model = PLATOModel("fleet")
    score = model._achievement_test(["Room entrance transforms"], "room transforms")
    assert score == 1.0


def test_model_achievement_test_without_expectation():
    model = PLATOModel("fleet")
    assert model._achievement_test(["narrative"], "") == 0.5


def test_achievement_loss_returns_scores(loss_fn):
    result = loss_fn.compute(
        action="Moved the king to an empty column",
        outcome="Revealed a hidden ace",
        description="Kings fill empty columns so the ace became available for the foundation",
        source_knowledge="Kings fill empty columns. Aces start foundations.",
    )
    assert 0.0 <= result["loss"] <= 1.0
    assert 0.0 <= result["action_coverage"] <= 1.0
    assert "narrative_gradient" in result


def test_understandings_scores_better_than_rote_repetition(loss_fn):
    genuine = loss_fn.compute(
        action="Moved the king to an empty column",
        outcome="Revealed a hidden ace",
        description="Because kings fill empty columns the ace underneath became available for the foundation",
        source_knowledge="Kings fill empty columns. Aces start foundations.",
    )
    rote = loss_fn.compute(
        action="Moved the king to an empty column",
        outcome="Revealed a hidden ace",
        description="Moved the king to an empty column",
        source_knowledge="Kings fill empty columns. Aces start foundations.",
    )
    assert genuine["loss"] < rote["loss"]
    assert genuine["originality"] > rote["originality"]


def test_concept_coverage():
    fn = AchievementLoss()
    assert fn._concept_coverage("the quick brown fox", "quick fox") == 1.0
    assert fn._concept_coverage("the quick brown fox", "slow turtle") == 0.0
    assert fn._concept_coverage("", "anything") == 0.0


def test_originality():
    fn = AchievementLoss()
    assert fn._originality("", "source") == 0.0
    assert fn._originality("totally different words", "source text") == 1.0


def test_season_summary_empty(loss_fn):
    assert loss_fn.season_summary() == {"seasons": 0, "mean_loss": 1.0}


def test_season_summary_with_episodes(loss_fn):
    loss_fn.compute(action="a", outcome="b", description="a b c")
    loss_fn.compute(action="x", outcome="y", description="q r s")
    summary = loss_fn.season_summary()
    assert summary["episodes"] == 2
    assert summary["best_loss"] <= summary["worst_loss"]
