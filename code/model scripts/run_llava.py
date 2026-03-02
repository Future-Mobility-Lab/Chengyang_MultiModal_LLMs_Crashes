import os
# let script only see cuda0 to avoid accelerate package
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import json
import re
import torch
from llava.model.builder      import load_pretrained_model
from llava.mm_utils           import get_model_name_from_path
from llava.eval.run_llava     import (
    disable_torch_init,
    conv_templates,
    DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
    load_images, process_images,
    tokenizer_image_token, IMAGE_TOKEN_INDEX
)

class LLaVAEvaluator:
    def __init__(self, model_path, model_base=None, device="cuda:0"):
        # prohibit PyTorch init
        disable_torch_init()
        
        model_name = get_model_name_from_path(model_path)
        self.tokenizer, self.model, self.image_processor, _ = \
            load_pretrained_model(model_path, model_base, model_name)
        
        self.device = torch.device(device)
        self.model.to(self.device).eval()

        # from conv_mode in run_llava.py
        name = model_name.lower()
        if "llama-2" in name:
            mode = "llava_llama_2"
        elif "mistral" in name:
            mode = "mistral_instruct"
        elif "v1.6-34b" in name:
            mode = "chatml_direct"
        elif "v1" in name:
            mode = "llava_v1"
        elif "mpt" in name:
            mode = "mpt"
        else:
            mode = "llava_v0"
        self.conv_template = conv_templates[mode]

    def ask(self, query, image_file, sep=",",
            temperature=0.0, top_p=1.0, num_beams=1, max_new_tokens=512):

        qs = query
        img_tok = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        if IMAGE_PLACEHOLDER in qs:
            token = img_tok if self.model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN
            qs = re.sub(IMAGE_PLACEHOLDER, token, qs)
        else:
            prefix = img_tok if self.model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN
            qs = prefix + "\n" + qs

        # prompt
        conv = self.conv_template.copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        files = image_file.split(sep)           
        images = load_images(files)
        image_sizes   = [im.size for im in images]
        images_tensor = process_images(images, self.image_processor, self.model.config) \
                            .to(self.device, dtype=torch.float16)

        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            out_ids = self.model.generate(
                input_ids,
                images      = images_tensor,
                image_sizes = image_sizes,
                do_sample   = bool(temperature > 0),
                temperature = temperature,
                top_p       = top_p,
                num_beams   = num_beams,
                max_new_tokens = max_new_tokens,
                use_cache   = True,
            )

        return self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0].strip()


if __name__ == "__main__":
    model_path     = "liuhaotian/llava-v1.5-7b"

    temperature     = 0.0
    top_p           = 1.0
    num_beams       = 1
    max_new_tokens  = 50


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

    results={}

    evaluator = LLaVAEvaluator(
        model_path=model_path,
        model_base=None,
        device="cuda:0"
    )
    for image_name in image_names:
        image_path = os.path.join(image_dir, image_name)
        image_id, _phase = os.path.splitext(image_name)[0].rsplit("_", 1)

        print(image_path)

        entry = {"image": image_name}
        
        for idx, (q, q_key) in enumerate(zip(questions, questions_key), start=1):
            ans = evaluator.ask(
                query=q,
                image_file=image_path,
                sep=",",
                temperature=temperature,
                top_p=top_p,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens
            )
            print(f"[Q{idx}] {q}\n[A{idx}] {ans}\n")
            entry[q_key] = ans

    results[image_id] = entry

json_output = json.dumps(results, ensure_ascii=False, indent=2)
print(json_output)

with open('qa_results.json', 'w', encoding='utf-8') as f:
    f.write(json_output)