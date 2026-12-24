"""Topic parsing and zero-shot topic scoring with E5 text embeddings."""
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from .encoders import E5TextEncoder


# Short labels are expanded into descriptive phrases so that abbreviations such as
# "CV" are not compared against papers as a bare two-letter token. Unknown topics
# still work: their own text is embedded unchanged.
TOPIC_HINTS: dict[str, str] = {
    "cv": "computer vision: image classification, object detection, image segmentation, visual representation learning, video understanding",
    "computer vision": "computer vision: image classification, object detection, image segmentation, visual representation learning, video understanding",
    "计算机视觉": "computer vision: image classification, object detection, image segmentation, visual recognition and representation learning",
    "object detection": "object detection in computer vision: bounding boxes, region proposals, vision backbones",
    "image classification": "image classification and visual recognition in computer vision",
    "image segmentation": "image segmentation and dense pixel-level visual understanding in computer vision",
    "nlp": "natural language processing and large language models: text understanding and generation, machine translation, question answering, language modeling",
    "natural language processing": "natural language processing and large language models: text understanding and generation, machine translation, question answering, language modeling",
    "自然语言处理": "natural language processing and large language models: text understanding, text generation and language modeling",
    "rl": "reinforcement learning: agents, policies, reward maximization, sequential decision making, policy gradient, Q-learning",
    "reinforcement learning": "reinforcement learning: agents, policies, reward maximization, sequential decision making, policy gradient, Q-learning",
    "强化学习": "reinforcement learning: agents, policies, reward maximization, sequential decision making and policy optimization",
    "generative models": "generative modeling: diffusion models, GANs, VAEs, image and video generation, likelihood-based models, flow matching",
    "generative model": "generative modeling: diffusion models, GANs, VAEs, image and video generation, likelihood-based models, flow matching",
    "generative ai": "generative modeling and generative artificial intelligence: diffusion models, GANs, image and text generation",
    "生成模型": "generative modeling: diffusion models, GANs, VAEs, image and video generation, flow-based models",
    "图像生成": "image generation and generative modeling: diffusion models, GANs, image synthesis",
    "multimodal": "multimodal learning: vision-language models, image-text contrastive learning, visual question answering, multimodal understanding and generation",
    "multimodal learning": "multimodal learning: vision-language models, image-text contrastive learning, visual question answering, multimodal understanding and generation",
    "多模态": "multimodal learning: vision-language models, image-text representation learning, visual question answering",
    "多模态学习": "multimodal learning: vision-language models, image-text contrastive learning and multimodal understanding",
    "robotics": "robotics and embodied intelligence: robot learning, vision-language-action policies, robot manipulation, planning and control in physical environments",
    "robotic learning": "robotics and embodied intelligence: robot learning, vision-language-action policies, robot manipulation, planning and control",
    "robotics and embodied ai": "robotics and embodied intelligence: robot learning, vision-language-action policies, robot manipulation, planning and control in physical environments",
    "embodied ai": "embodied artificial intelligence and robotics: robot learning, vision-language-action models, manipulation, navigation and planning",
    "具身智能": "embodied artificial intelligence: robot learning, vision-language-action models, manipulation, navigation and planning",
    "机器人": "robotics and embodied intelligence: robot learning, manipulation, navigation, planning and control",
    "self-supervised learning": "self-supervised representation learning: masked prediction, contrastive learning, auxiliary pretext tasks without labels",
    "自监督学习": "self-supervised representation learning: masked modeling, contrastive learning and visual feature learning without labels",
    "diffusion models": "diffusion probabilistic models and score-based generative modeling: denoising, sampling, image generation",
    "diffusion model": "diffusion probabilistic models and score-based generative modeling: denoising, sampling, image generation",
    "扩散模型": "diffusion probabilistic models and diffusion-based image generation: denoising and sampling",
    "representation learning": "representation learning and self-supervised feature learning: embeddings, contrastive objectives, masked modeling",
    "computer vision and pattern recognition": "computer vision and pattern recognition: visual recognition, object detection, image segmentation, representation learning",
    "deep learning": "deep learning: neural networks, representation learning, training objectives and model architectures",
    "深度学习": "deep learning: neural networks, representation learning, training objectives and model architectures",
}


def parse_topics(raw: str | Sequence[str]) -> list[str]:
    """Split comma/semicolon-separated topics, trim whitespace, and remove duplicates."""
    if isinstance(raw, str):
        parts = re.split(r"[,，;；\n]+", raw)
    else:
        parts = [str(item) for item in raw]
    topics: list[str] = []
    seen: set[str] = set()
    for part in parts:
        topic = " ".join(part.strip().split())
        if not topic:
            continue
        key = topic.casefold()
        if key not in seen:
            seen.add(key)
            topics.append(topic)
    if not topics:
        raise ValueError("Provide at least one topic, for example: --topics \"CV, NLP, RL\"")
    folders = [safe_topic_folder(topic).casefold() for topic in topics]
    if len(set(folders)) != len(folders):
        raise ValueError("Two topics map to the same output folder name after sanitizing")
    return topics


def safe_topic_folder(topic: str) -> str:
    """Return a cross-platform folder name derived from a free-form topic label."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", topic).strip(" .")
    name = " ".join(name.split())
    if not name:
        name = "topic"
    reserved = {"con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6",
                "com7", "com8", "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6",
                "lpt7", "lpt8", "lpt9"}
    if name.casefold() in reserved:
        name = "_" + name
    if name.startswith("."):
        name = "_" + name
    return name[:80]


def topic_description(topic: str) -> str:
    hint = TOPIC_HINTS.get(topic.strip().casefold())
    return f"{topic}: {hint}" if hint else topic


def encode_topics(topics: Sequence[str], encoder: E5TextEncoder) -> np.ndarray:
    return encoder.encode_queries([topic_description(topic) for topic in topics])


def score_topics(chunk_embeddings: np.ndarray, topic_embeddings: np.ndarray) -> np.ndarray:
    """Aggregate chunk-topic cosines into one non-negative score per topic.

    The score blends the average chunk similarity (what the paper is mostly
    about) with the average of its three strongest passages (localized topic
    evidence). It is a ranking score, not a calibrated probability.
    """
    chunks = np.asarray(chunk_embeddings, dtype=np.float32)
    topics = np.asarray(topic_embeddings, dtype=np.float32)
    if chunks.ndim != 2 or topics.ndim != 2 or chunks.size == 0 or topics.size == 0:
        raise ValueError("chunk_embeddings and topic_embeddings must be non-empty 2-D arrays")
    similarities = chunks @ topics.T
    mean_score = similarities.mean(axis=0)
    k = min(3, similarities.shape[0])
    strongest = np.partition(similarities, similarities.shape[0] - k, axis=0)[-k:].mean(axis=0)
    return 0.55 * strongest + 0.45 * mean_score


def rank_topics(
    chunk_embeddings: np.ndarray, topic_embeddings: np.ndarray, topics: Sequence[str]
) -> list[dict]:
    """Return every topic sorted from most to least similar for one indexed paper."""
    scores = score_topics(chunk_embeddings, topic_embeddings)
    if len(scores) != len(topics):
        raise ValueError("number of topic embeddings does not match number of topic names")
    order = sorted(range(len(topics)), key=lambda index: float(scores[index]), reverse=True)
    return [{"topic": topics[index], "score": float(scores[index])} for index in order]
