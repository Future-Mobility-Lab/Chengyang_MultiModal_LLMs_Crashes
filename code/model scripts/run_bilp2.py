import os
import json
import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration

model_dir       = "./blip2-opt-2.7b"
image_dir       = "./dataset-screenshot/mid"
output_file     = "qa_results_blip2.json"
device          = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

temperature     = 0.0
top_p           = 1.0
num_beams       = 1
max_new_tokens  = 16

questions_test = [
    "Describe the image",
    "Is the accident at an intersection? (answer Yes or No)",
]

questions = [
    "Is the primary lighting condition daytime? (answer Yes or No)",
    "Is the accident at an intersection? (answer Yes or No)",
    "Are trucks or large vans visible? (answer Yes or No)",
    "Are pedestrians visible near the impact zone? (answer Yes or No)",
    "Is there exactly one—and only one—vehicle involved in the collision? (answer Yes or No)",
    "Are there exactly two—and only two—vehicles involved in the collision? (answer Yes or No)",
    "Are three or more vehicles involved in the collision? (answer Yes or No)",
    "Is Rear impact occurred? (answer Yes or No)",
    "Is Side impact occurred? (answer Yes or No)",
    "Is major damage visible? (answer Yes or No)",
    "Is the vehicle overturned? (answer Yes or No)",
    "Is debris visible on the road? (answer Yes or No)",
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

print(f"Loading BLIP-2 model from `{model_dir}` to {device} …")
processor = Blip2Processor.from_pretrained(model_dir, local_files_only=True)
model = Blip2ForConditionalGeneration.from_pretrained(
    model_dir,
    torch_dtype=torch.float16,
    local_files_only=True
).to(device)
print("Model loaded.")

image_names = [
    fn for fn in os.listdir(image_dir)
    if fn.lower().endswith("_mid.png")
]
results = {}

for image_name in image_names:
    image_id, _ = os.path.splitext(image_name)[0].rsplit("_", 1)
    image_path = os.path.join(image_dir, image_name)
    print(f"\nProcessing {image_name} …")
    
    img = Image.open(image_path).convert("RGB")

    entry = {"image": image_name}

    for q, q_key in zip(questions, questions_key):
    
        prompt = f"Question: {q}\nAnswer:"
        inputs = processor(images=img, text=prompt, return_tensors="pt")
        #inputs = processor(images=img, text=q, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, torch.float16)

        input_ids      = inputs["input_ids"].to(device) # stays LongTensor
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)


        out_ids = model.generate(
            pixel_values    = pixel_values,
            input_ids       = input_ids,
            attention_mask  = attention_mask,
            max_new_tokens  = max_new_tokens,
            temperature     = temperature,
            top_p           = top_p,
            num_beams       = num_beams
        )
        ans = processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
        entry[q_key] = ans
        #print(f"  Q: {q}\n  A: {ans}")
        print(f"完整输出为：\n{ans}")

    results[image_id] = entry

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\nAll done! Results saved to `{output_file}`.")

