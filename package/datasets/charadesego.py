"""Creates a temporal version of the CHARADESEGO Dataset."""
import os
import re
import editdistance

import pandas as pd
import numpy as np
from termcolor import colored
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from package.utils.io import load_json
from external.utils_videoclip import DSAligner


def active_event_description_combiner(X_desc, Y_desc, tau):
    """Combines textual descriptions of event X, Y related by temporal relation tau."""
    return X_desc + " " + tau + " " + Y_desc


def passive_event_description_combiner(X_desc, Y_desc, tau):
    """Combines textual descriptions of event X, Y related by temporal relation tau."""
    return tau + " " + X_desc + " " + Y_desc


def remove_multiple_spaces(string):
    return re.sub(' +', ' ', string)


def check_close_enough(desc, gen_desc, threshold=10):
    return editdistance.eval(desc, gen_desc) < threshold


def swap_event_descriptions(description, X_desc, Y_desc, tau):
    description = description.lower()
    X_desc = X_desc.lower()
    Y_desc = Y_desc.lower()
    tau = tau.lower()
    
    active_before = re.compile(rf"^{re.escape(X_desc)}\s+{re.escape(tau)}\s+{re.escape(Y_desc)}$")
    passive_before = re.compile(rf"^{re.escape(tau)}\s+{re.escape(X_desc)}\s+{re.escape(Y_desc)}$")
    
    if active_before.match(description) or passive_before.match(description):
        # Reverse the events exactly once, as in TEMPO.
        if passive_before.match(description):
            return passive_event_description_combiner(Y_desc, X_desc, tau)
        return active_event_description_combiner(Y_desc, X_desc, tau)
    else:
        raise ValueError(f"Could not match the description: {description}")


def process_time_annotation(annotation, video_duration, truncate_video_at=30., clip_duration=5.):
    """Returns actual timestamps from annotations."""

    t_start, t_end = annotation
    t_start = t_start * clip_duration
    
    video_duration = min(truncate_video_at, video_duration)
    t_end = min((t_end + 1) * clip_duration, video_duration)
    
    return t_start, t_end


class CHARADESEGO(Dataset):
    """Dataset definition for CHARADESEGO."""
    def __init__(
            self,
            video_dir,
            split_path,
            feat_dir,
            subset_path=None,
            use_time_bdry=True,
            add_metadata=True,
            print_example=False,
        ):
        super().__init__()
        self.video_dir = video_dir
        self.feat_dir = feat_dir
        self.add_metadata = add_metadata
        self.subset_path = subset_path
        self.print_example = print_example
        
        print()
        print(colored(">>> Loading data from {}".format(split_path), "yellow"))
        
        # load split
        data = load_json(split_path)
        
        if subset_path is not None:
            subset = pd.read_csv(subset_path)
            video_ids = subset["video"].tolist()
            data = [d for d in data if d["video"] in video_ids]

        data = [d for d in data if d.get("temporal_preposition") in ["before", "after"]]

        for d in data:
            # d["desc_y"] = re.sub(r'(\w+)/s\b', r'\1s', d["desc_y"])
            # d["description"] = re.sub(r'(\w+)/s\b', r'\1s', d["description"])
            
            # d["desc_x"] = re.sub(r'(\w+)/(?:\w+)+', r'\1', d["desc_x"])
            # d["desc_y"] = re.sub(r'(\w+)/(?:\w+)+', r'\1', d["desc_y"])
            # d["description"] = re.sub(r'(\w+)/(?:\w+)+', r'\1', d["description"])
            d["description"] = f"{d['desc_x']} {d['temporal_preposition']} {d['desc_y']}".lower()
            d["temporal_preposition"] = d["temporal_preposition"]
        data = [d for d in data if d["description"].count(d["temporal_preposition"]) == 1]

            
        # remove instances without npy features
        indices = []
        for i, d in enumerate(data):
            d["event_X"] = {
                "description": d["desc_x"],
                "time_in_secs": (d["start_x"], d["end_x"])
            }
            d["event_Y"] = {
                "description": d["desc_y"],
                "time_in_secs": (d["start_y"], d["end_y"])
            }
            del d["desc_x"], d["start_x"], d["end_x"]
            del d["desc_y"], d["start_y"], d["end_y"]

            # make certain keys lowercase
        for i in range(len(data)):
            data[i]["event_X"]["description"] = data[i]["event_X"]["description"].lower()
            data[i]["event_Y"]["description"] = data[i]["event_Y"]["description"].lower()
            data[i]["description"] = data[i]["description"].lower()
        
        data = [d for i, d in enumerate(data) if i not in indices]
        data = self.filter_data(data)
        
        # add start and end times
        self.use_time_bdry = use_time_bdry
        for i, d in enumerate(data):
            sx, ex = d["event_X"]["time_in_secs"]
            sy, ey = d["event_Y"]["time_in_secs"]
            s = min(sx, sy)
            e = max(ex, ey)
            data[i]["start_time"], data[i]["end_time"] = s, e
            
            # interval = d["train_times"][0]
            # interval = process_time_annotation(interval, video_duration=30.)
            # data[i]["start_time"], data[i]["end_time"] = interval

        # add metadata
        # if self.add_metadata:
        #     for i, d in enumerate(data):
        #         data[i]["metadata"] = {
        #             "video_id": d["video"],
        #             "temporal_preposition": d["temporal_preposition"],
        #             "text_x": d["event_X"]["description"],
        #             "start_x": d["event_X"]["time_in_secs"][0],
        #             "end_x": d["event_X"]["time_in_secs"][1],
        #             "text_y": d["event_Y"]["description"],
        #             "start_y": d["event_Y"]["time_in_secs"][0],
        #             "end_y": d["event_Y"]["time_in_secs"][1],
        #         }
        
        use_balanced=False
        if use_balanced:
            df = pd.DataFrame(data)
            
            t_to_count = df["temporal_preposition"].value_counts()
            min_count = t_to_count.min()
            # sample min_count from each temporal preposition
            indices = []
            for t in t_to_count.index:
                indices.extend(
                    df[df.temporal_preposition == t].sample(n=min_count).index.tolist()
                )
            
            data = [d for i, d in enumerate(data) if i in indices]
            print(">>> Using balanced set with {} instances.".format(len(data)))
        
        self.data = data
        video_ids = np.unique([d["video"] for d in data])

        print(
            colored(
                ">>> Loaded {} instances from {} unique videos.".format(
                    len(data), len(video_ids)
                ),
                "yellow"
            )
        )
        
        # load text tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self._tok_cache = {}
        
        # aligner: converts video and text tokens into model-ingestible tensors
        self.aligner = DSAligner(max_video_len=32, max_len=96, bert_name="bert-base-uncased")
    
    def _tokenize(self, text):
        ids = self._tok_cache.get(text)
        if ids is None:
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            self._tok_cache[text] = ids
        return list(ids)

    def filter_data(self, data):
        """Filters data to only have instances with temporal prepositions."""
        print(">>> Filtering data based on temporal prepositions...")
        filtered_data = []
        for instance in data:
            if instance["temporal_preposition"] in ["before", "after"]:
                filtered_data.append(instance)
        
        final_data = []
        num_exceptions = 0
        for d in filtered_data:
            try:
                final_data.append(d)
            except Exception as e:
                num_exceptions += 1
        
        print(f">>> {num_exceptions} exceptions")
        print(colored(f">>> Number of filtered instances: {len(final_data)}", "yellow"))
        return final_data

    def __len__(self):
        return len(self.data)
    
    def video_path(self, video_id):
        candidate_path = os.path.join(self.video_dir, video_id + ".mp4")
        if os.path.exists(candidate_path):
            return candidate_path
        else:
            try:
                candidate_path = os.path.join(self.video_dir, video_id)
                assert os.path.exists(candidate_path), f"video {video_id} not found"
            except:
                raise ValueError(f"video {video_id} not found")
    
    def feature_path(self, video_id):
        return os.path.join(self.feat_dir, video_id + ".npy")
    
    def __getitem__(self, index):
        outputs = dict()
        instance = self.data[index]
        video_id = instance["video"]
        outputs["video_id"] = video_id
        outputs["temporal_preposition"] = instance["temporal_preposition"]
        
        feat_path = self.feature_path(video_id)
        video_tokens = np.load(feat_path)
        
        if self.use_time_bdry:
            start_X, end_X = instance["event_X"]["time_in_secs"]
            video_tokens_X = video_tokens[int(start_X):int(end_X)]
            start_Y, end_Y = instance["event_Y"]["time_in_secs"]
            video_tokens_Y = video_tokens[int(start_Y):int(end_Y)]
            
            if instance["temporal_preposition"] == "before":
                video_tokens = np.concatenate([video_tokens_X, video_tokens_Y])
                video_tokens_swapped = np.concatenate([video_tokens_Y, video_tokens_X])
            else:
                video_tokens = np.concatenate([video_tokens_Y, video_tokens_X])
                video_tokens_swapped = np.concatenate([video_tokens_X, video_tokens_Y])

        X_desc = instance["event_X"]["description"].lower()
        Y_desc = instance["event_Y"]["description"].lower()
        tau = instance["temporal_preposition"].lower()
        text = f"{X_desc} {tau} {Y_desc}"

        outputs["text"] = text
        text_tokens = self._tokenize(text)
        inputs = self.aligner(video_id, video_tokens, text_tokens)
        outputs.update(inputs)

        inputs_swapped = self.aligner(video_id, video_tokens_swapped, text_tokens)
        outputs.update({
            "vfeats_swapped": inputs_swapped["vfeats"],
            "vmasks_swapped": inputs_swapped["vmasks"]
        })

        text_swapped = swap_event_descriptions(
            text,
            X_desc,
            Y_desc,
            tau
        )
        outputs["text_swapped"] = text_swapped
        text_tokens_swapped = self._tokenize(text_swapped)
        inputs_swapped = self.aligner(video_id, video_tokens, text_tokens_swapped)
        outputs.update({
            "caps_swapped": inputs_swapped["caps"],
            "cmasks_swapped": inputs_swapped["cmasks"]
        })

        if self.print_example and index == 701:
            print(":::::: Example instance ::::::")
            print("Original Text:", text)
            print("Swapped Text:", text_swapped)
            print("Event X:", X_desc)
            print("Event Y:", Y_desc)
            print("Temporal Relation:", tau)
            print("::::::::::::::::::::::::::::::")

        return outputs


def load_dataset(
        data_root,
        video_dir="CharadesEgo/CharadesEgo_v1",
        feat_dir="CharadesEgo/feat/feat_how2_s3d",
        split_dir="CharadesEgo/initial_release_data",
        mode="val", subset="temporal_1k",
    ):
    assert mode in ["train", "val", "test"]
    video_dir = os.path.join(
        data_root, video_dir,
    )
    feat_dir = os.path.join(
        data_root, feat_dir,
    )

    split_dir = os.path.join(
        data_root, split_dir,
    )
    split_path = os.path.join(
        split_dir, f"CharadesEgo_{mode}.json",
    )
    if mode == "train":
        # assert subset is None, \
        #     "subset should be None for training"
        subset_path = None
    else:
        assert subset is not None, \
            "subset should not be None for validation/test"
        subset_path = os.path.join(
            split_dir, f"CharadesEgo_{mode}_{subset}.csv",
        )
    dataset = CHARADESEGO(
        video_dir=None,
        split_path=split_path,
        feat_dir=feat_dir,
        subset_path=subset_path,
        use_time_bdry=True,
    )
    return dataset


if __name__ == "__main__":
    from tqdm import tqdm
    from package.utils.log import print_update

    print_update("> TESTING CHARADESEGO DATASET", color="green")

    data_root = "all_datasets"
    dataset = load_dataset(data_root=data_root, mode="train", subset=None, print_example=True)
    # dataset = load_dataset(data_root=data_root, mode="val", subset="temporal_1k")
    # dataset = load_dataset(data_root=data_root, mode="test", subset="temporal_1k")

    i = 701
    instance = dataset[i]
    assert instance["vfeats"].shape == instance["vfeats_swapped"].shape
    assert instance["vmasks"].shape == instance["vmasks_swapped"].shape
    assert instance["caps"].shape == instance["caps_swapped"].shape
    assert instance["cmasks"].shape == instance["cmasks_swapped"].shape
    
    print(">>> Running a sanity check...")
    data = dataset.data
    for i in tqdm(range(len(data)), desc="Sanity check"):
        d = data[i]

        desc = d["description"]
        X_desc = d["event_X"]["description"]
        X_time = d["event_X"]["time_in_secs"]
        Y_desc = d["event_Y"]["description"]
        Y_time = d["event_Y"]["time_in_secs"]
        tau = d["temporal_preposition"]
        # print(tau, X_time, Y_time)

        if tau == "before":
            assert X_time[1] <= Y_time[0]
        else:
            assert X_time[0] >= Y_time[1]
        
        # check feature existance
        feat_path = dataset.feature_path(d["video"])
        assert os.path.exists(feat_path), f"feature not found at {feat_path}"
        
        start_X, end_X = d["event_X"]["time_in_secs"]
        start_Y, end_Y = d["event_Y"]["time_in_secs"]
        
        if tau == "before":
            assert end_X <= start_Y, f"error in time boundaries at index {i}"
        else:
            assert end_Y <= start_X, f"error in time boundaries at index {i}"

    print_update("< FINISHED TESTING CHARADESEGO DATASET", color="green")