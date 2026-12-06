import json
import os
from collections import defaultdict
from pathlib import Path


def _answer_label(value):
    value = str(value).strip().upper()
    return value[0] if value else ""


def _sample(
    benchmark,
    sample_id,
    video,
    video_path,
    question,
    candidates,
    answer,
    domain="",
    problem_type="",
    data_type="",
    video_caption="",
    breakdowns=None,
    metadata=None,
):
    return {
        "benchmark": benchmark,
        "sample_id": str(sample_id),
        "video": str(video),
        "video_path": str(video_path),
        "video_id": Path(video).stem,
        "video_caption": video_caption,
        "question": question,
        "candidates": list(candidates),
        "answer": _answer_label(answer),
        "domain": domain,
        "problem_type": problem_type,
        "data_type": data_type,
        "breakdowns": dict(breakdowns or {}),
        "benchmark_metadata": dict(metadata or {}),
    }


def _load_worldsense(data_path, video_dir):
    with open(data_path, "r", encoding="utf-8") as handle:
        qa_data = json.load(handle)

    samples = []
    for video_id, video_record in qa_data.items():
        for key in video_record:
            if not key.startswith("task"):
                continue
            task = video_record[key]
            video = video_record["video_id"] + ".mp4"
            domain = video_record.get("domain", "")
            problem_type = task.get("task_type", key)
            data_type = task.get("task_domain", "")
            samples.append(
                _sample(
                    benchmark="worldsense",
                    sample_id=f"{video_id}:{key}",
                    video=video,
                    video_path=os.path.join(video_dir, video),
                    question=task["question"],
                    candidates=task["candidates"],
                    answer=task["answer"],
                    domain=domain,
                    problem_type=problem_type,
                    data_type=data_type,
                    video_caption=video_record.get("video_caption", ""),
                    breakdowns={
                        "domain": domain,
                        "problem_type": problem_type,
                    },
                )
            )
    return samples


def _load_avut(data_path, video_dir):
    with open(data_path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)

    samples = []
    for index, row in enumerate(rows):
        video = os.path.basename(row["video_path"])
        task_type = row.get("task_type", "")
        video_type = row.get("video_type", "")
        candidates = [
            f"{label}. {row[f'option_{label}']}"
            for label in ("A", "B", "C", "D")
        ]
        samples.append(
            _sample(
                benchmark="avut",
                sample_id=row.get("QA_id", index),
                video=video,
                video_path=os.path.join(video_dir, video),
                question=row["question"],
                candidates=candidates,
                answer=row["answer"],
                domain=video_type,
                problem_type=task_type,
                breakdowns={
                    "task_type": task_type,
                    "video_type": video_type,
                },
                metadata={"QA_id": row.get("QA_id")},
            )
        )
    return samples


def _load_dailyomni(data_path, video_dir):
    with open(data_path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)

    samples = []
    for index, row in enumerate(rows):
        video_id = row["video_id"]
        video = os.path.join(video_id, f"{video_id}_video.mp4")
        qa_type = row.get("Type", "")
        video_category = row.get("video_category", "")
        video_duration = row.get("video_duration", "")
        samples.append(
            _sample(
                benchmark="dailyomni",
                sample_id=index,
                video=video,
                video_path=os.path.join(video_dir, video),
                question=row["Question"],
                candidates=row["Choice"],
                answer=row["Answer"],
                domain=video_category,
                problem_type=qa_type,
                data_type=video_duration,
                breakdowns={
                    "qa_type": qa_type,
                    "video_category": video_category,
                    "video_duration": video_duration,
                },
                metadata={"video_duration": video_duration},
            )
        )
    return samples


def _read_arrow(path):
    import pyarrow as pa
    import pyarrow.ipc as ipc

    with pa.memory_map(str(path), "r") as source:
        return ipc.open_stream(source).read_all().to_pylist()


def _load_videomme(data_path, video_dir):
    rows = _read_arrow(data_path)
    samples = []
    for index, row in enumerate(rows):
        video = row["videoID"] + ".mp4"
        duration = row.get("duration", "")
        domain = row.get("domain", "")
        sub_category = row.get("sub_category", "")
        task_type = row.get("task_type", "")
        samples.append(
            _sample(
                benchmark="videomme",
                sample_id=row.get("question_id", index),
                video=video,
                video_path=os.path.join(video_dir, video),
                question=row["question"],
                candidates=row["options"],
                answer=row["answer"],
                domain=domain,
                problem_type=task_type,
                data_type=sub_category,
                breakdowns={
                    "duration": duration,
                    "domain": domain,
                    "sub_category": sub_category,
                    "task_type": task_type,
                },
                metadata={
                    "duration": duration,
                    "question_id": row.get("question_id"),
                    "sub_category": sub_category,
                    "task_type": task_type,
                },
            )
        )
    return samples


def _load_omnivideobench(data_path, video_dir):
    import pyarrow.parquet as pq

    rows = pq.read_table(data_path).to_pylist()
    samples = []
    for index, row in enumerate(rows):
        video = row["video"]
        if os.path.basename(os.path.normpath(video_dir)) == "videos":
            video = os.path.basename(video)
        question_type = row.get("question_type", "")
        audio_type = row.get("audio_type", "")
        video_type = row.get("video_type", "")
        duration = row.get("duration", "")
        samples.append(
            _sample(
                benchmark="omnivideobench",
                sample_id=index,
                video=video,
                video_path=os.path.join(video_dir, video),
                question=row["question"],
                candidates=row["options"],
                answer=row["correct_option"],
                domain=video_type,
                problem_type=question_type,
                data_type=audio_type,
                breakdowns={
                    "question_type": question_type,
                    "audio_type": audio_type,
                    "video_type": video_type,
                },
                metadata={
                    "duration": duration,
                    "question_type": question_type,
                    "audio_type": audio_type,
                    "video_type": video_type,
                },
            )
        )
    return samples


LOADERS = {
    "worldsense": _load_worldsense,
    "avut": _load_avut,
    "dailyomni": _load_dailyomni,
    "videomme": _load_videomme,
    "omnivideobench": _load_omnivideobench,
}


def load_benchmark(benchmark, data_path, video_dir):
    return LOADERS[benchmark](data_path, video_dir)


def aggregate_breakdown_accuracy(results):
    totals = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    for result in results:
        for dimension, value in result.get("breakdowns", {}).items():
            stats = totals[dimension][str(value)]
            stats["total"] += 1
            if result.get("is_correct", False):
                stats["correct"] += 1

    aggregated = {}
    for dimension, values in totals.items():
        aggregated[dimension] = {}
        for value, stats in values.items():
            aggregated[dimension][value] = {
                "accuracy": stats["correct"] / stats["total"],
                "correct": stats["correct"],
                "total": stats["total"],
            }
    return aggregated


def benchmark_metric_fields(results):
    breakdowns = aggregate_breakdown_accuracy(results)
    fields = {"benchmark_breakdown_accuracy": breakdowns}
    fields.update(
        {f"{dimension}_accuracy": values for dimension, values in breakdowns.items()}
    )
    return fields
