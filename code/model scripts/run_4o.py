import os
import json
import base64
from openai import OpenAI

# —— 参数区 —— #
API_BASE = 'https://api.nuwaapi.com/v1'
API_KEY  = 'sk-6mm7wv9Ac9YcMtk8lfbFgUe1pNcFacspPn6GmzNSjgDOqgqi'
MODEL    = 'gpt-4o'
TEMPERATURE = 0.0
TOP_P       = 1.0
MAX_TOKENS  = 20

questions = [
    "Is the primary lighting condition daytime? (Yes / No)",
    "Is the accident at an intersection? (Yes / No)",
    "Are trucks or large vans visible? (Yes / No)",
    "Are pedestrians visible near the impact zone? (Yes / No)",
    "Is there exactly one—and only one—vehicle involved in the collision? (answer Yes or No)",
    "Are there exactly two—and only two—vehicles involved in the collision? (answer Yes or No)",
    "Are three or more vehicles involved in the collision? (answer Yes or No)",
    "Rear impact occurred? (Yes / No)",
    "Side impact occurred? (Yes / No)",
    "Is major damage visible? (Yes / No)",
    "Is the vehicle overturned? (Yes / No)",
    "Is debris visible on the road? (Yes / No)",
]
questions_key = [
    "is_daytime",
    "is_at_intersection",
    "trucks_vans_visible",
    "pedestrians_visible",
    "exactly_one_vehicle_involved",
    "exactly_two_vehicles_involved",
    "three_or_more_vehicles_involved",
    "rear_impact",
    "side_impact",
    "major_damage_visible",
    "vehicle_overturned_visible",
    "debris_visible"
]

image_dir = "./1/mid"
image_paths = [
    os.path.join(image_dir, fn)
    for fn in os.listdir(image_dir)
    if fn.lower().endswith("_mid.png")
]

client = OpenAI(base_url=API_BASE, api_key=API_KEY)

results = {}

for image_path in image_paths:
    # base64
    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    with open(image_path, "rb") as img_f:
        b64_str = base64.b64encode(img_f.read()).decode('utf-8')
    data_uri = f"data:{mime};base64,{b64_str}"

    # entry
    image_name = os.path.basename(image_path)
    image_id = os.path.splitext(image_name)[0].rsplit("_", 1)[0]
    entry = {"image": image_name}

    for q, key in zip(questions, questions_key):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text",      "text": q}
                    ]
                }
            ],
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
        )
        answer = resp.choices[0].message.content.strip()
        print(f"[{image_name}][{key}] {answer}")
        entry[key] = answer

    results[image_id] = entry

with open('qa_4o_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("All done. Results written to qa_results.json")
