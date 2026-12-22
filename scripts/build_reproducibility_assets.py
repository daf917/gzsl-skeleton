from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEEDS = [20260825, 20260826, 20260827]

NTU120_CLASSES = [
    "drink water",
    "eat meal/snack",
    "brushing teeth",
    "brushing hair",
    "drop",
    "pickup",
    "throw",
    "sitting down",
    "standing up from sitting position",
    "clapping",
    "reading",
    "writing",
    "tear up paper",
    "wear jacket",
    "take off jacket",
    "wear a shoe",
    "take off a shoe",
    "wear on glasses",
    "take off glasses",
    "put on a hat/cap",
    "take off a hat/cap",
    "cheer up",
    "hand waving",
    "kicking something",
    "reach into pocket",
    "hopping one foot jumping",
    "jump up",
    "make a phone call/answer phone",
    "playing with phone/tablet",
    "typing on a keyboard",
    "pointing to something with finger",
    "taking a selfie",
    "check time from watch",
    "rub two hands together",
    "nod head/bow",
    "shake head",
    "wipe face",
    "salute",
    "put the palms together",
    "cross hands in front",
    "sneeze/cough",
    "staggering",
    "falling",
    "touch head",
    "touch chest",
    "touch back",
    "touch neck",
    "nausea or vomiting condition",
    "use a fan",
    "punching/slapping other person",
    "kicking other person",
    "pushing other person",
    "pat on back of other person",
    "point finger at the other person",
    "hugging other person",
    "giving something to other person",
    "touch other person's pocket",
    "handshaking",
    "walking towards each other",
    "walking apart from each other",
    "put on headphone",
    "take off headphone",
    "shoot at the basket",
    "bounce ball",
    "tennis bat swing",
    "juggling table tennis balls",
    "hush",
    "flick hair",
    "thumb up",
    "thumb down",
    "make ok sign",
    "make victory sign",
    "staple book",
    "counting money",
    "cutting nails",
    "cutting paper using scissors",
    "snapping fingers",
    "open bottle",
    "sniff smell",
    "squat down",
    "toss a coin",
    "fold paper",
    "ball up paper",
    "play magic cube",
    "apply cream on face",
    "apply cream on hand back",
    "put on bag",
    "take off bag",
    "put something into a bag",
    "take something out of a bag",
    "open a box",
    "move heavy objects",
    "shake fist",
    "throw up cap/hat",
    "hands up both hands",
    "cross arms",
    "arm circles",
    "arm swings",
    "running on the spot",
    "butt kicks kick backward",
    "cross toe touch",
    "side kick",
    "yawn",
    "stretch oneself",
    "blow nose",
    "hit other person with something",
    "wield knife towards other person",
    "knock over other person",
    "grab other person's stuff",
    "shoot at other person with a gun",
    "step on foot",
    "high-five",
    "cheers and drink",
    "carry something with other person",
    "take a photo of other person",
    "follow other person",
    "whisper in other person's ear",
    "exchange things with other person",
    "support somebody with hand",
    "finger-guessing game",
]

UCF101_CLASSES = [
    "ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling", "BalanceBeam",
    "BandMarching", "BaseballPitch", "Basketball", "BasketballDunk", "BenchPress",
    "Biking", "Billiards", "BlowDryHair", "BlowingCandles", "BodyWeightSquats",
    "Bowling", "BoxingPunchingBag", "BoxingSpeedBag", "BreastStroke", "BrushingTeeth",
    "CleanAndJerk", "CliffDiving", "CricketBowling", "CricketShot", "CuttingInKitchen",
    "Diving", "Drumming", "Fencing", "FieldHockeyPenalty", "FloorGymnastics",
    "FrisbeeCatch", "FrontCrawl", "GolfSwing", "Haircut", "Hammering", "HammerThrow",
    "HandstandPushups", "HandstandWalking", "HeadMassage", "HighJump", "HorseRace",
    "HorseRiding", "HulaHoop", "IceDancing", "JavelinThrow", "JugglingBalls",
    "JumpRope", "JumpingJack", "Kayaking", "Knitting", "LongJump", "Lunges",
    "MilitaryParade", "Mixing", "MoppingFloor", "Nunchucks", "ParallelBars",
    "PizzaTossing", "PlayingCello", "PlayingDaf", "PlayingDhol", "PlayingFlute",
    "PlayingGuitar", "PlayingPiano", "PlayingSitar", "PlayingTabla", "PlayingViolin",
    "PoleVault", "PommelHorse", "PullUps", "Punch", "PushUps", "Rafting",
    "RockClimbingIndoor", "RopeClimbing", "Rowing", "SalsaSpin", "ShavingBeard",
    "Shotput", "SkateBoarding", "Skiing", "Skijet", "SkyDiving", "SoccerJuggling",
    "SoccerPenalty", "StillRings", "SumoWrestling", "Surfing", "Swing",
    "TableTennisShot", "TaiChi", "TennisSwing", "ThrowDiscus", "TrampolineJumping",
    "Typing", "UnevenBars", "VolleyballSpiking", "WalkingWithDog", "WallPushups",
    "WritingOnBoard", "YoYo",
]

HMDB51_CLASSES = [
    "brush_hair", "cartwheel", "catch", "chew", "clap", "climb", "climb_stairs",
    "dive", "draw_sword", "dribble", "drink", "eat", "fall_floor", "fencing",
    "flic_flac", "golf", "handstand", "hit", "hug", "jump", "kick", "kick_ball",
    "kiss", "laugh", "pick", "pour", "pullup", "punch", "push", "pushup",
    "ride_bike", "ride_horse", "run", "shake_hands", "shoot_ball", "shoot_bow",
    "shoot_gun", "sit", "situp", "smile", "smoke", "somersault", "stand",
    "swing_baseball", "sword", "sword_exercise", "talk", "throw", "turn", "walk",
    "wave",
]

PKU_MMD_CLASSES = json.loads((ROOT / "data" / "pku_mmd_classes.json").read_text(encoding="utf-8"))

DATASETS = {
    "ntu60": NTU120_CLASSES[:60],
    "ntu120": NTU120_CLASSES,
    "ucf101": UCF101_CLASSES,
    "pku_mmd": PKU_MMD_CLASSES,
    "hmdb51": HMDB51_CLASSES,
}

SPLIT_COUNTS = {
    "ntu60": (55, 5),
    "ntu120": (110, 10),
    "ucf101": (80, 21),
    "pku_mmd": (46, 5),
    "hmdb51": (31, 20),
}

PROVIDED_UNSEEN = {
    "ucf101": [
        [0, 3, 10, 18, 21, 25, 32, 39, 41, 47, 50, 56, 67, 72, 75, 80, 84, 87, 92, 96, 100],
        [2, 6, 14, 20, 26, 30, 36, 40, 45, 52, 57, 61, 68, 73, 78, 81, 86, 90, 94, 98, 99],
        [4, 8, 12, 16, 23, 28, 34, 38, 43, 49, 55, 60, 65, 70, 76, 82, 85, 89, 93, 97, 100],
    ],
    "pku_mmd": [
        [7, 13, 24, 34, 49],
        [8, 14, 26, 39, 48],
        [0, 11, 20, 29, 50],
    ],
}


def write_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def split_payload(dataset: str, classes: List[str], seen: Iterable[int], unseen: Iterable[int], protocol: str, index: int, seed: int | None) -> Dict:
    seen = list(seen)
    unseen = list(unseen)
    return {
        "dataset": dataset,
        "protocol": protocol,
        "split_index": index,
        "seed": seed,
        "index_base": 0,
        "num_classes": len(classes),
        "seen_count": len(seen),
        "unseen_count": len(unseen),
        "seen_classes": [{"class_id": i, "one_based_label": i + 1, "name": classes[i]} for i in seen],
        "unseen_classes": [{"class_id": i, "one_based_label": i + 1, "name": classes[i]} for i in unseen],
    }


def write_split_csv(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "one_based_label", "name", "set"])
        for item in payload["seen_classes"]:
            writer.writerow([item["class_id"], item["one_based_label"], item["name"], "seen"])
        for item in payload["unseen_classes"]:
            writer.writerow([item["class_id"], item["one_based_label"], item["name"], "unseen"])


def write_splits() -> None:
    for dataset, classes in DATASETS.items():
        seen_count, unseen_count = SPLIT_COUNTS[dataset]
        all_ids = list(range(len(classes)))
        for split_idx, seed in enumerate(RANDOM_SEEDS, 1):
            rng = random.Random(seed + len(classes))
            unseen = sorted(rng.sample(all_ids, unseen_count))
            seen = [i for i in all_ids if i not in unseen]
            payload = split_payload(dataset, classes, seen, unseen, "3-split random", split_idx, seed)
            base = ROOT / "data" / "splits" / dataset / f"random_split_{split_idx}"
            write_json(base.with_suffix(".json"), payload)
            write_split_csv(base.with_suffix(".csv"), payload)

        if dataset in PROVIDED_UNSEEN:
            for split_idx, unseen in enumerate(PROVIDED_UNSEEN[dataset], 1):
                unseen = sorted(unseen)
                seen = [i for i in all_ids if i not in unseen]
                payload = split_payload(dataset, classes, seen, unseen, "3-split provided", split_idx, None)
                base = ROOT / "data" / "splits" / dataset / f"provided_split_{split_idx}"
                write_json(base.with_suffix(".json"), payload)
                write_split_csv(base.with_suffix(".csv"), payload)


def main() -> None:
    write_splits()
    print("Class split files written.")


if __name__ == "__main__":
    main()
