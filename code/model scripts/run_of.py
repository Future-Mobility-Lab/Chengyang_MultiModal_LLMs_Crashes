import os
from open_flamingo import create_model_and_transforms
from huggingface_hub import snapshot_download, hf_hub_download
import torch
from PIL import Image
from PIL import ImageFilter 
import requests
import json


class PATH:
    #lm_path = "path for mpt-7b"
    #lm_tokenizer_path = "path for mpt-7b"
    #checkpoint_path = "path for openflamingo v2 checkpoint.pt"
    lm_path  = snapshot_download("anas-awadalla/mpt-7b")
    lm_tokenizer_path   = snapshot_download("anas-awadalla/mpt-7b")
    checkpoint_path = hf_hub_download("openflamingo/OpenFlamingo-9B-vitl-mpt7b", "checkpoint.pt")
args = PATH()
device_set = 'cuda:0'
device = torch.device(device_set)

flamingo,image_processor,tokenizer = create_model_and_transforms(
    clip_vision_encoder_path = 'ViT-L-14',
    clip_vision_encoder_pretrained = "openai",
    lang_encoder_path = args.lm_path,
    tokenizer_path = args.lm_tokenizer_path,
    cross_attn_every_n_layers=4,
    # new params
    inference=True,
    precision ='fp16',
    device = device_set,
    checkpoint_path = args.checkpoint_path,
)

questions = [
    "Is the primary lighting condition daytime? (Yes / No)",
    "Is the accident at an intersection? (Yes / No)",
    "Are trucks or large vans visible? (Yes / No)",
    "Are pedestrians visible near the impact zone? (Yes / No)",
    "Exactly one vehicle involved? (Yes / No)",
    "Exactly two vehicles involved? (Yes / No)",
    "Three or more vehicles involved? (Yes / No)",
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

image_dir = "./dataset-screenshot/mid"
image_names = [
    fname
    for fname in os.listdir(image_dir)
    if fname.lower().endswith("_mid.png")
]

example_one = Image.open("exp1.png")
example_two = Image.open("exp2.png")
demo_image_one = Image.open("test-006.jpg")

# query_image=query_image.filter(ImageFilter.GaussianBlur(radius=11))  
tokenizer.padding_side = "left" # For generation padding tokens should be on the left
# lang_x = tokenizer(
#     ["<image>Question:How many is the cats in the image? Short answer:two.<|endofchunk|><image>Question:What color is the wall? Short answer:white.<|endofchunk|><image>Question:How many is the oranges in the image? Short answer:"],
#     return_tensors="pt",
# )
# add the demonstrations question and answer.
"""
lang_x = tokenizer(
["<image>Question: Is the primary lighting condition daytime? (Yes / No) Answer: Yes. <|endofchunk|><image>Is the primary lighting condition daytime? (Yes / No) Answer: No <|endofchunk|><image>Question: What kind of animals in the image? Answer:"],
    return_tensors="pt",
)
"""

history_texts = [
    "<image>Question: Is the primary lighting condition daytime? (Yes / No) Answer: Yes.<|endofchunk|>",
    "<image>Question: Is the primary lighting condition daytime? (Yes / No) Answer: No.<|endofchunk|>",
]
tokenizer.add_special_tokens({"eos_token": "<|endofchunk|>"})

results={}

for image_name in image_names:
    image_path = os.path.join(image_dir, image_name)
    image_id, _phase = os.path.splitext(image_name)[0].rsplit("_", 1)

    demo_image_one = Image.open(image_path)
    print(image_path)

    entry = {"image": image_name}

    vision_x = [image_processor(example_one).unsqueeze(0), image_processor(example_two).unsqueeze(0), image_processor(demo_image_one).unsqueeze(0)]
    vision_x = torch.cat(vision_x, dim=0)
    vision_x = vision_x.unsqueeze(1).unsqueeze(0)
    vision_x = vision_x.to(device).half()
    print(vision_x.device)

    for q, q_key in zip(questions, questions_key):
        #prompt_chunks = history_texts + [f"<image>Question: {q} Answer:"]
        lang_x = tokenizer(
            [f"<image>Question: Is the primary lighting condition daytime? (Yes / No) Answer: Yes. <|endofchunk|><image>Is the primary lighting condition daytime? (Yes / No) Answer: No <|endofchunk|><image>Question: {q} Answer:"],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        input_ids=lang_x["input_ids"]
        attention_mask = lang_x["attention_mask"]
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        generated_text = flamingo.generate(
            vision_x=vision_x,
            lang_x=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=5,
            num_beams=3,
        )
        print(tokenizer.decode(generated_text[0]))
        full = tokenizer.decode(generated_text[0], skip_special_tokens=True)

        # Answer: ,then endofchunk (if exists)
        answer = (
            full
            .split("Answer:")[-1]
            .split("<|endofchunk|>")[0]
            .strip()
        )
        entry[q_key] = answer
        print(f"Q: {q}\nA: {answer}\n")
    
    results[image_id] = entry


json_output = json.dumps(results, ensure_ascii=False, indent=2)
print(json_output)

with open('qa_results.json', 'w', encoding='utf-8') as f:
    f.write(json_output)
