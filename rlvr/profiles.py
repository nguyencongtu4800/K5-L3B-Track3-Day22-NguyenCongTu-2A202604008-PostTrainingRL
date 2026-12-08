"""Build default GRPO and DAPO trainer configuration."""

import copy

# Hạ tầng chung của hai profile (tên trường theo GRPOConfig của TRL 1.19.0).
_SHARED = {
    # Batch: 8 x 4 = 32 completion mỗi bước = 4 nhóm x G=8; phải chia hết cho num_generations.
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 4,
    "num_generations": 8,
    # Rollout reuse: mỗi lần sinh dùng cho 2 bước update.
    "num_iterations": 2,
    "max_steps": 60,
    # Sinh rollout.
    "max_completion_length": 128,
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
    # Objective: không KL, advantage chuẩn hóa theo std nhóm, ratio cấp token.
    "beta": 0.0,
    "scale_rewards": "group",
    "importance_sampling_level": "token",
    # Optimizer.
    "learning_rate": 2e-05,
    "optim": "adamw_torch",
    "gradient_checkpointing": True,
    # Logging và template.
    "logging_steps": 1,
    "report_to": "none",
    "remove_unused_columns": False,
    "chat_template_kwargs": {"enable_thinking": False},
}

# Bốn khóa phân biệt GRPO và DAPO.
_SPECIFIC = {
    "grpo": {
        "loss_type": "grpo",                 # trung bình theo completion rồi theo batch
        "epsilon": 0.2,                      # clip đối xứng [0.8, 1.2]
        "epsilon_high": 0.2,
        "mask_truncated_completions": False,
    },
    "dapo": {
        "loss_type": "dapo",                 # trung bình trên mọi token của batch
        "epsilon": 0.2,                      # Clip-Higher: [0.8, 1.28]
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,  # completion bị cắt không vào loss
    },
}

# Callback theo thứ tự khai báo trong rlvr/rewards.py.
_REWARDS = {
    "grpo": ["correctness_reward", "format_reward"],
    "dapo": ["correctness_reward", "format_reward", "overlong_penalty"],
}


def _check_name(name) -> None:
    if not isinstance(name, str) or name not in _SPECIFIC:
        raise ValueError("name phải là grpo hoặc dapo.")


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    _check_name(name)
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là str khác rỗng.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed phải là int không âm.")

    config = copy.deepcopy(_SHARED)  # bản sao sâu: không chia sẻ dict lồng giữa các lần gọi
    config.update(output_dir=out_dir, seed=seed, fp16=False, bf16=False)
    config.update(_SPECIFIC[name])
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    _check_name(name)
    names = list(_REWARDS[name])
    return names, [1.0] * len(names)
