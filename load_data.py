import asyncio
from ultralytics.data.converter import convert_ndjson_to_yolo

yaml_path = asyncio.run(
    convert_ndjson_to_yolo(
        "/run/media/satya-pallavarjula/SSD/VS code/Leaf/tomato-leaf-disease-detectionv2icoco.ndjson",
        output_path="./datasets"
    )
)

print(yaml_path)