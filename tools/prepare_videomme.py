"""Convert official Video-MME parquet annotations to the evaluator's Arrow stream."""
import argparse
import json
from pathlib import Path


def convert(source, output):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(source)
    rows = table.to_pylist()
    if any(r['answer'] not in 'ABCD' or len(r['options']) != 4 for r in rows):
        raise ValueError('Unexpected Video-MME options or answers')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(output), 'wb') as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    with pa.memory_map(str(output), 'r') as source_file:
        assert pa.ipc.open_stream(source_file).read_all().to_pylist() == rows
    print(json.dumps(dict(samples=len(rows), videos=len({r['videoID'] for r in rows}),
                          order_preserved=True, output=str(output))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    convert(args.parquet, args.output)


if __name__ == '__main__':
    main()
