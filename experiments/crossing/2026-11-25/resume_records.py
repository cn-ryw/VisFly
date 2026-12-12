"""Join only the valid PPO prefix and the new segment, without rewriting either."""
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def training_records(directory):
    if (directory / "cold-resume.json").exists():
        return directory / "verified"
    return directory


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def join_records(directory, segment, dest, end):
    """Prepare an auditable view, also usable for a partial check while training."""
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.summary.writer.record_writer import RecordWriter

    info = read(segment / "cold-resume.json")
    boundary = info["prefix_agent_steps"]
    if not boundary < end <= info["final_target"]:
        raise ValueError("Expected a completed sample after the cold restart")
    prefix = Path(info["snapshot"]).parent
    if prefix.name != directory.name or info["arm"] != directory.name:
        raise ValueError("Resume snapshot belongs to a different arm")
    dest.mkdir(parents=True, exist_ok=True)
    previous = info["prefix_resets"]
    for name in ("training.csv", "resets.csv"):
        old = [row for row in csv_rows(prefix / name) if int(row["agent_steps"]) <= boundary]
        new = [row for row in csv_rows(segment / name) if int(row["agent_steps"]) <= end]
        if int(old[-1]["agent_steps"]) != boundary or int(new[-1]["agent_steps"]) != end:
            raise ValueError(f"Missing last row of a saved interval in {name}")
        if name == "resets.csv":
            for row in new:
                for key in ("accepted_teams", "rejected_teams", "peer_terminals"):
                    row[key] = int(row[key]) + previous[key]
                row["min_accepted_m"] = min(float(row["min_accepted_m"]), previous["min_accepted_m"])
        with (dest / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(old[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(old + new)
    for name in ("training-teams.jsonl", "peer-contacts.jsonl"):
        with (dest / name).open("w") as output:
            for source, lower, upper in ((prefix, 0, boundary), (segment, boundary, end)):
                with (source / name).open() as stream:
                    for line in stream:
                        step = json.loads(line)["agent_steps"]
                        if step > upper:
                            break
                        if step <= lower:
                            raise ValueError(f"Overlapping interval in {source / name}")
                        output.write(line)
    # Keep original wall times and event payloads for the existing TensorBoard verifier.
    tb = dest / "PPO_paper_crossing_1"
    tb.mkdir(exist_ok=True)
    with (tb / "events.out.tfevents.joined").open("wb") as file:
        writer = RecordWriter(file)
        for source, lower, upper in ((directory, 0, boundary), (segment, boundary, end)):
            event_file, = source.glob("PPO_paper_crossing_*/events.out.tfevents.*")
            for raw in RawEventFileLoader(str(event_file)).Load():
                event = Event.FromString(raw)
                if lower < event.step <= upper or (not lower and event.file_version):
                    writer.write(raw)
        writer.flush()
    return info
