"""Creates a temporal version of the TEMPO Dataset."""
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
from torch.utils.data import Subset
import ast
import json


def active_event_description_combiner(X_desc, Y_desc, tau):
    """Combines textual descriptions of event X, Y related by temporal relation tau."""
    return X_desc + " " + tau + " " + Y_desc

# class ListDataset(Dataset):
#     def __init__(self, data_list):
#         """

#         """
#         self.data_list = data_list

#     def __len__(self):
#         return len(self.data_list)

#     def __getitem__(self, idx):
#         return self.data_list[idx]

def passive_event_description_combiner(X_desc, Y_desc, tau):
    """Combines textual descriptions of event X, Y related by temporal relation tau."""
    return tau + " " + X_desc + " " + Y_desc

def get_initial_train_dataset(clr, easy_data, middle_data, complex_data):
    """Build the initial training subset in increasing order of difficulty."""
    train_easy_dataset = easy_data
    train_middle_dataset = middle_data
    train_complex_dataset = complex_data

    full_len = len(train_easy_dataset) + len(train_middle_dataset) + len(train_complex_dataset)

    required_samples = int(clr * full_len)
    selected_samples = []
    remained_easy = []
    remained_middle = []
    remained_complex = []
    remaining = required_samples

    easy_len = len(train_easy_dataset)
    take_from_easy = min(easy_len, remaining)
    if take_from_easy > 0:
        selected_samples.extend(train_easy_dataset[:take_from_easy])
        remaining -= take_from_easy
        remained_easy.extend(train_easy_dataset[take_from_easy:])
        print(f"Selected {take_from_easy} easy samples, {remaining} still needed.")
    else:
        remained_easy.extend(train_easy_dataset)

    if remaining > 0:
        middle_len = len(train_middle_dataset)
        take_from_middle = min(middle_len, remaining)
        if take_from_middle > 0:
            selected_samples.extend(train_middle_dataset[:take_from_middle])
            remaining -= take_from_middle
            remained_middle.extend(train_middle_dataset[take_from_middle:])
            print(f"Selected {take_from_middle} intermediate samples, {remaining} still needed.")
        else:
            remained_middle.extend(train_middle_dataset)
    else:
        remained_middle.extend(train_middle_dataset)

    if remaining > 0:
        complex_len = len(train_complex_dataset)
        take_from_complex = min(complex_len, remaining)
        if take_from_complex > 0:
            selected_samples.extend(train_complex_dataset[:take_from_complex])
            remaining -= take_from_complex
            remained_complex.extend(train_complex_dataset[take_from_complex:])
            print(f"Selected {take_from_complex} complex samples, {remaining} still needed.")
        else:
            remained_complex.extend(train_complex_dataset)
    else:
        remained_complex.extend(train_complex_dataset)

    if len(selected_samples) < required_samples:
        raise ValueError(f"Selected {len(selected_samples)} samples out of {required_samples} requested.")

    print(f"Initial training set size: {len(selected_samples)}")

    remained_train_dataset = remained_easy + remained_middle + remained_complex

    initial_train_dataset = selected_samples
    return initial_train_dataset, remained_train_dataset


def get_additional_samples(addition_ratio, remaining_data):
    """Add eligible samples in increasing order of difficulty."""
    required_additional = int(addition_ratio * (len(remaining_data['easy']) + len(remaining_data['middle']) + len(remaining_data['complex'])))

    additional_samples = []
    remaining = required_additional

    for category in ['easy', 'middle', 'complex']:
        category_len = len(remaining_data[category])
        take = min(category_len, remaining)
        if take > 0:
            additional_samples.extend(remaining_data[category][:take])
            remaining -= take
            remaining_data[category] = remaining_data[category][take:]
            print(f"Selected {take} additional samples from {category}, {remaining} still needed.")
        if remaining == 0:
            break

    if len(additional_samples) < required_additional:
        raise ValueError(f"Selected {len(additional_samples)} additional samples out of {required_additional} requested.")
    
    print(f"Additional samples: {len(additional_samples)}")
    return additional_samples

def remove_multiple_spaces(string):
    return re.sub(' +', ' ', string)


def check_close_enough(desc, gen_desc, threshold=10):
    return editdistance.eval(desc, gen_desc) < threshold


def swap_event_descriptions(description, X_desc, Y_desc, tau):
    assert tau in description, "[{}] not in [{}]".format(tau, description)
    assert X_desc in description, "[{}] not in [{}]".format(X_desc, description)
    assert Y_desc in description, "[{}] not in [{}]".format(Y_desc, description)
    
    if check_close_enough(description, active_event_description_combiner(X_desc, Y_desc, tau)):
        return active_event_description_combiner(Y_desc, X_desc, tau)
    elif check_close_enough(description, passive_event_description_combiner(X_desc, Y_desc, tau)):
        return passive_event_description_combiner(Y_desc, X_desc, tau)
    else:
        # import ipdb; ipdb.set_trace()
        print(description)
        print(X_desc, " | " ,Y_desc, " | ", tau)
        print("-" * 80)
        raise ValueError("Description does not match any combiner.")


def process_time_annotation(annotation, video_duration, truncate_video_at=30., clip_duration=5.):
    """Returns actual timestamps from annotations."""

    t_start, t_end = annotation
    t_start = t_start * clip_duration
    
    video_duration = min(truncate_video_at, video_duration)
    t_end = min((t_end + 1) * clip_duration, video_duration)
    
    return t_start, t_end

# def load_base_dataset(video_dir, split_path, feat_dir, subset_path):
#     return non_CL_TEMPOTL(video_dir, split_path, feat_dir, subset_path, use_time_bdry=True)

# def load_CL_dataset(dataset, video_dir, split_path, feat_dir, subset_path, division):
#     print(colored(f">>> Loading CL data from {split_path}","yellow"))
#     easy_dataset = CL_TEMPOTL(
#         video_dir, split_path, feat_dir, subset_path, samples={'easy': dataset.easy_samples}, use_time_bdry=True, sample_key='easy'
#     )

#     middle_dataset = CL_TEMPOTL(
#         video_dir, split_path, feat_dir, subset_path, samples={'middle': dataset.middle_samples}, use_time_bdry=True, sample_key='middle'
#     )

#     complex_dataset = CL_TEMPOTL(
#         video_dir, split_path, feat_dir, subset_path, samples={'complex': dataset.complex_samples}, use_time_bdry=True, sample_key='complex'
#     )

#     return easy_dataset, middle_dataset, complex_dataset
class SampleCategorizer:
    def categorize_samples(self, data):
        """ Categorize samples based on Total Score. """
        easy_samples = [item for item in data if 0 <= item.get('Total Score', 0) < 5]
        middle_samples = [item for item in data if 5 <= item.get('Total Score', 0) < 7]
        complex_samples = [item for item in data if 7 <= item.get('Total Score', 0) <= 10]
        return {
            'easy': easy_samples,
            'middle': middle_samples,
            'complex': complex_samples
    }

class TokenizerAligner:
    tokenizer = None
    aligner = None

    @classmethod
    def initialize(cls):
        if cls.tokenizer is None:
            bert_local_path = os.path.join(os.path.dirname(__file__), "..", "..", "bert-base-uncased")
            cls.tokenizer = AutoTokenizer.from_pretrained(bert_local_path)
            cls.aligner = DSAligner(max_video_len=32, max_len=96, bert_name=bert_local_path)
            print(">>> Tokenizer and Aligner loaded.")
        else:
            print(">>> Using already loaded Tokenizer and Aligner.")

class CL_ACTIVITYNET(Dataset):
    """Dataset definition for CL_TEMPO"""


    tokenizer = None
    aligner = None

    def __init__(
            self,
            video_dir,
            split_path,
            feat_dir,
            division,
            clr,
            mode,
            subset_path=None,
            use_time_bdry=True,
            add_metadata=True,
            print_example=False,
    ):
        super().__init__()
        self.video_dir = video_dir  # None
        self.feat_dir = feat_dir    
        self.add_metadata = add_metadata # True
        self.subset_path = subset_path 
        self.print_example = print_example # False
        self.division = division # True
        self.clr = clr # 0.7
        self.mode = mode # train
        self.difficulty_levels = []  

        print()
        print(colored(">>> Loading data from {}".format(split_path), "yellow"))

        # load split
        data = load_json(split_path)

        if mode == "train":

            self.use_time_bdry = use_time_bdry
            categorizer = SampleCategorizer()
            
            sorted_data = sorted(data, key=lambda x: x.get('Total Score',0))
            
            categorized = categorizer.categorize_samples(sorted_data)
        
            train_easy_dataset = categorized['easy']
            train_middle_dataset = categorized['middle']
            train_complex_dataset = categorized['complex']

            selected_data, remained_data = get_initial_train_dataset(clr, train_easy_dataset, train_middle_dataset, train_complex_dataset)

            self.data = selected_data

            self.remained_data = remained_data

            self._calculate_difficulty_scores() 

            video_ids = np.unique([d["video"] for d in data])
            print(
                colored(
                    ">>> Loaded {} instances from {} unique videos.".format(
                        len(data), len(video_ids)
                    ),
                    "yellow"
                )
            )
            
            video_id_dir = os.path.dirname(split_path)
            txt_file_path = os.path.join(video_id_dir, 'video_ids.txt')
            # Check if the file already exists
            if not os.path.exists(txt_file_path):
                # If the file does not exist, create it and write the unique video_ids
                with open(txt_file_path, 'w') as file:
                    for video_id in video_ids:
                        file.write(f"{video_id}\n")
                print("Unique video IDs have been written to video_ids.txt.")
            else:
                # If the file exists, skip writing
                print("video_ids.txt already exists. Skipping write operation.")

        else:
            print(colored(">>> Loading subset from {}".format(subset_path), "blue"))
            subset = pd.read_csv(subset_path)
            video_ids = subset["video"].tolist()
            annot_ids = subset["annotation_id"].tolist()
            data = [
                d for d in data if d["video"] in video_ids and d["annotation_id"] in annot_ids
            ]
        
            # remove non temporal instances
            data = [
                d for d in data if "before" in d["annotation_id"] or "after" in d["annotation_id"]
            ]
            for i in range(len(data)):
                data[i]["temporal_preposition"] = data[i]["annotation_id"].split("_")[0]
            
            # remove instances with multiple temporal relations
            data = [d for d in data if d["description"].count(d["temporal_preposition"]) == 1]
            
            # make certain keys lowercase
            for i, d in enumerate(data):
                data[i]["annotation_id"] = data[i]["annotation_id"].lower()
                data[i]["description"] = data[i]["description"].lower()
                data[i]["reference_description"] = data[i]["reference_description"].lower()
                
                # remove newline
                data[i]["description"] = data[i]["description"].strip("\n")
                data[i]["reference_description"] = data[i]["reference_description"].strip("\n")
            
                # remove commas
                data[i]["description"] = remove_multiple_spaces(
                    data[i]["description"].replace(",", "")
                ).strip()
                data[i]["reference_description"] = remove_multiple_spaces(
                    data[i]["reference_description"].replace(",", "")
                ).strip()
            
            # remove instances without npy features
            indices = []
            for i, d in enumerate(data):
                video_id = d["video"]
                if not os.path.exists(self.feature_path(video_id)):
                    indices.append(i)

            # delete indices
            data = [d for i, d in enumerate(data) if i not in indices]
                    
            # filter instances with temporal prepositions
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
            if self.add_metadata:
                for i, d in enumerate(data):
                    data[i]["metadata"] = {
                        "video_id": d["video"],
                        "temporal_relation": d["temporal_preposition"],
                        "text_x": d["event_X"]["description"],
                        "start_x": d["event_X"]["time_in_secs"][0],
                        "end_x": d["event_X"]["time_in_secs"][1],
                        "text_y": d["event_Y"]["description"],
                        "start_y": d["event_Y"]["time_in_secs"][0],
                        "end_y": d["event_Y"]["time_in_secs"][1],
                    }
            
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


        TokenizerAligner.initialize()

        self.tokenizer = TokenizerAligner.tokenizer
        self.aligner = TokenizerAligner.aligner

    def _calculate_difficulty_scores(self):
        """Compute a difficulty score for each sample."""
        for d in self.data:
            time_span = d['end_time'] - d['start_time']
            text_len = len(d['description'].split())
            self.difficulty_levels.append(time_span * 0.7 + text_len * 0.3)

    def dynamic_partition(self, strategy):
        """Partition samples using the selected curriculum strategy."""
        strategy_thresholds = [
            (0.2, 0.5),
            (0.4, 0.7),
            (0.6, 0.9)
        ]
        
        low, high = strategy_thresholds[strategy]
        indices = [i for i, score in enumerate(self.difficulty_levels) 
                 if low <= score < high]
        return Subset(self, indices[:int(len(indices)*0.3)])

    def update_strategy_history(self, strategy, metrics):
        """Record the selected strategy."""
        self.strategy_history.append({
            'epoch': len(self.strategy_history),
            'strategy': strategy,
            'R1': metrics['R1'],
            'accuracy': metrics['accuracy']
        })

    def filter_data(self, data):
        """Filters data to only have instances with temporal prepositions."""
        print(">>> Filtering data based on temporal prepositions...")
        filtered_data = []
        for instance in data:
            if "before" in instance["annotation_id"] or "after" in instance["annotation_id"]:
                filtered_data.append(instance)
        
        # check if each instance has event X, event Y (description and times)
        final_data = []
        num_exceptions = 0
        for i, d in enumerate(filtered_data):
            assert len(d["context"]) == 2 and len(d["train_times"]) == 1
            
            temporal_preposition = d["annotation_id"].split("_")[0]
            
            instance = filtered_data[i]
            instance["temporal_preposition"] = temporal_preposition
            # filtered_data[i]["temporal_preposition"] = temporal_preposition
            
            desc = d["description"]
            instance["description"] = desc
            
            # if the sentence starts with the temporal_preposition
            # then need to get the event X and Y carefully
            if desc.startswith(temporal_preposition):
                desc = desc.replace(temporal_preposition, "", 1).strip()

                if temporal_preposition == "before":
                    num_exceptions += 1
                    event_X_desc = d["reference_description"]
                    event_Y_desc = desc.split(event_X_desc)[1].replace(",", "").strip()
                    # BUGFIX: swap event X and Y
                    event_X_desc, event_Y_desc = event_Y_desc, event_X_desc
                else:
                    event_X_desc = d["reference_description"]
                    event_Y_desc = desc.split(event_X_desc)[1].replace(",", "").strip()

                event_Y_desc = event_Y_desc.strip()
                event_X_desc = event_X_desc.strip()
                # IMPORTANT
                instance["description"] = f"{event_X_desc} {temporal_preposition} {event_Y_desc}"

            else:
                if temporal_preposition == "before":
                    event_Y_desc = d["reference_description"]
                    event_X_desc = desc.split(" " + temporal_preposition + " " + event_Y_desc)[0]
                else:
                    event_Y_desc = d["reference_description"]
                    event_X_desc = desc.split(" " + temporal_preposition + " " + event_Y_desc)[0]
            
            event_X_times = d["train_times"][0]
            event_Y_times = d["context"]

            # if temporal_preposition == "before":
            #     event_X_times = d["train_times"][0]
            #     event_Y_times = d["context"]
            # else:
            #     event_Y_times = d["train_times"][0]
            #     event_X_times = d["context"]

            event_X_time_in_secs = process_time_annotation(
                event_X_times, video_duration=30.,
            )
            event_Y_time_in_secs = process_time_annotation(
                event_Y_times, video_duration=30.,
            )
            
            instance["event_X"] = {
                "description": event_X_desc,
                "time_in_secs": event_X_time_in_secs,
            }
            instance["event_Y"] = {
                "description": event_Y_desc,
                "time_in_secs": event_Y_time_in_secs,
            }
            
            if instance["event_X"]["description"].strip() == "" or \
                instance["event_Y"]["description"].strip() == "":
                continue
            
            final_data.append(instance)

        print(">>> {} exceptions".format(num_exceptions))
        print(colored(">>> Number of filtered instances: " + str(len(final_data)) + "\n", "yellow"))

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
        
        outputs["temporal_relation"] = instance["temporal_preposition"]

        # # process video: obtain video tokens (S3D features)
        # video_path = self.video_path(video_id)
        # outputs["video_path"] = video_path
        
        if self.add_metadata:
            outputs["metadata"] = instance["metadata"]

        feat_path = self.feature_path(video_id)
        video_tokens = np.load(feat_path)
        if self.use_time_bdry:
            # start, end = instance["start_time"], instance["end_time"]
            # start, end = int(start), int(end)
            # video_tokens = video_tokens[start:end]
            # outputs["start_time"] = start
            # outputs["end_time"] = end
            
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
        
        # process text: obtain text tokens (BERT tokenizer)

        text_event_x = instance["event_X"]["description"]
        text_event_y = instance["event_Y"]["description"]
        temporal_rel = instance["temporal_preposition"]
        
        use_first_then = False
        if use_first_then:
            if temporal_rel == "before":
                text = "First, " + text_event_x + ". Then, " + text_event_y + "."
            else:
                text = "First, " + text_event_y + ". Then, " + text_event_x + "."
        else:
            text = instance["description"]

        outputs["text"] = text
        text_tokens = self.tokenizer(text, add_special_tokens=False)["input_ids"]

        # add forward video tokens
        # align: convert video and text tokens into model-ingestible tensors
        inputs = self.aligner(video_id, video_tokens, text_tokens)
        outputs.update(inputs)
        
        # add reverse video tokens
        inputs = self.aligner(video_id, video_tokens_swapped, text_tokens)
        outputs.update({"vfeats_swapped": inputs["vfeats"], "vmasks_swapped": inputs["vmasks"]})
        
        if use_first_then:
            if temporal_rel == "before":
                text_swapped = "First, " + text_event_y + ". Then, " + text_event_x + "."
            else:
                text_swapped = "First, " + text_event_x + ". Then, " + text_event_y + "."
        else:
            text_swapped = swap_event_descriptions(
                text,
                instance["event_X"]["description"],
                instance["event_Y"]["description"],
                instance["temporal_preposition"],
            )

        outputs["text_swapped"] = text_swapped
        text_tokens = self.tokenizer(text_swapped, add_special_tokens=False)["input_ids"]
        inputs_swapped = self.aligner(video_id, video_tokens, text_tokens)
        outputs.update(
            dict(caps_swapped=inputs_swapped["caps"], cmasks_swapped=inputs_swapped["cmasks"])
        )

        if self.print_example and index == 701:
            print(":::::: Example instance ::::::")
            print("Text:", outputs["text"])
            print("Text swapped:", outputs["text_swapped"])

            print("Event X: ", self.data[index]["event_X"])
            print("Relation:", outputs["temporal_relation"])
            print("Event Y: ", self.data[index]["event_Y"])
            print("::::::::::::::::::::::::::::::")
            print()

        return outputs


class CL_add_ACTIVITYNET(Dataset):
    """Dataset definition for CL_add_ACTIVITYNET"""
    tokenizer = None
    aligner = None

    def __init__(
            self,
            mode,
            add_train,
    ):
        super().__init__()
        self.mode = mode 
        self.add_train = add_train
        print()


        self.data = add_train
        TokenizerAligner.initialize()

        self.tokenizer = TokenizerAligner.tokenizer
        self.aligner = TokenizerAligner.aligner

    def filter_data(self, data):

        print(">>> Filtering data based on temporal prepositions...")
        filtered_data = []
        for instance in data:
            if "before" in instance["annotation_id"] or "after" in instance["annotation_id"]:
                filtered_data.append(instance)
        
        # check if each instance has event X, event Y (description and times)
        final_data = []
        num_exceptions = 0
        for i, d in enumerate(filtered_data):
            assert len(d["context"]) == 2 and len(d["train_times"]) == 1
            
            temporal_preposition = d["annotation_id"].split("_")[0]
            
            instance = filtered_data[i]
            instance["temporal_preposition"] = temporal_preposition
            # filtered_data[i]["temporal_preposition"] = temporal_preposition
            
            desc = d["description"]
            instance["description"] = desc
            
            # if the sentence starts with the temporal_preposition
            # then need to get the event X and Y carefully
            if desc.startswith(temporal_preposition):
                desc = desc.replace(temporal_preposition, "", 1).strip()

                if temporal_preposition == "before":
                    num_exceptions += 1
                    event_X_desc = d["reference_description"]
                    event_Y_desc = desc.split(event_X_desc)[1].replace(",", "").strip()
                    # BUGFIX: swap event X and Y
                    event_X_desc, event_Y_desc = event_Y_desc, event_X_desc
                else:
                    event_X_desc = d["reference_description"]
                    event_Y_desc = desc.split(event_X_desc)[1].replace(",", "").strip()

                event_Y_desc = event_Y_desc.strip()
                event_X_desc = event_X_desc.strip()
                # IMPORTANT
                instance["description"] = f"{event_X_desc} {temporal_preposition} {event_Y_desc}"

            else:
                if temporal_preposition == "before":
                    event_Y_desc = d["reference_description"]
                    event_X_desc = desc.split(" " + temporal_preposition + " " + event_Y_desc)[0]
                else:
                    event_Y_desc = d["reference_description"]
                    event_X_desc = desc.split(" " + temporal_preposition + " " + event_Y_desc)[0]
            
            event_X_times = d["train_times"][0]
            event_Y_times = d["context"]

            # if temporal_preposition == "before":
            #     event_X_times = d["train_times"][0]
            #     event_Y_times = d["context"]
            # else:
            #     event_Y_times = d["train_times"][0]
            #     event_X_times = d["context"]

            event_X_time_in_secs = process_time_annotation(
                event_X_times, video_duration=30.,
            )
            event_Y_time_in_secs = process_time_annotation(
                event_Y_times, video_duration=30.,
            )
            
            instance["event_X"] = {
                "description": event_X_desc,
                "time_in_secs": event_X_time_in_secs,
            }
            instance["event_Y"] = {
                "description": event_Y_desc,
                "time_in_secs": event_Y_time_in_secs,
            }
            
            if instance["event_X"]["description"].strip() == "" or \
                instance["event_Y"]["description"].strip() == "":
                continue
            
            final_data.append(instance)

        print(">>> {} exceptions".format(num_exceptions))
        print(colored(">>> Number of filtered instances: " + str(len(final_data)) + "\n", "yellow"))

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
        
        outputs["temporal_relation"] = instance["temporal_preposition"]

        # # process video: obtain video tokens (S3D features)
        # video_path = self.video_path(video_id)
        # outputs["video_path"] = video_path
        
        if self.add_metadata:
            outputs["metadata"] = instance["metadata"]

        feat_path = self.feature_path(video_id)
        video_tokens = np.load(feat_path)
        if self.use_time_bdry:
            # start, end = instance["start_time"], instance["end_time"]
            # start, end = int(start), int(end)
            # video_tokens = video_tokens[start:end]
            # outputs["start_time"] = start
            # outputs["end_time"] = end
            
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
        
        # process text: obtain text tokens (BERT tokenizer)

        text_event_x = instance["event_X"]["description"]
        text_event_y = instance["event_Y"]["description"]
        temporal_rel = instance["temporal_preposition"]
        
        use_first_then = False
        if use_first_then:
            if temporal_rel == "before":
                text = "First, " + text_event_x + ". Then, " + text_event_y + "."
            else:
                text = "First, " + text_event_y + ". Then, " + text_event_x + "."
        else:
            text = instance["description"]

        outputs["text"] = text
        text_tokens = self.tokenizer(text, add_special_tokens=False)["input_ids"]

        # add forward video tokens
        # align: convert video and text tokens into model-ingestible tensors
        inputs = self.aligner(video_id, video_tokens, text_tokens)
        outputs.update(inputs)
        
        # add reverse video tokens
        inputs = self.aligner(video_id, video_tokens_swapped, text_tokens)
        outputs.update({"vfeats_swapped": inputs["vfeats"], "vmasks_swapped": inputs["vmasks"]})
        
        if use_first_then:
            if temporal_rel == "before":
                text_swapped = "First, " + text_event_y + ". Then, " + text_event_x + "."
            else:
                text_swapped = "First, " + text_event_x + ". Then, " + text_event_y + "."
        else:
            text_swapped = swap_event_descriptions(
                text,
                instance["event_X"]["description"],
                instance["event_Y"]["description"],
                instance["temporal_preposition"],
            )

        outputs["text_swapped"] = text_swapped
        text_tokens = self.tokenizer(text_swapped, add_special_tokens=False)["input_ids"]
        inputs_swapped = self.aligner(video_id, video_tokens, text_tokens)
        outputs.update(
            dict(caps_swapped=inputs_swapped["caps"], cmasks_swapped=inputs_swapped["cmasks"])
        )

        if self.print_example and index == 701:
            print(":::::: Example instance ::::::")
            print("Text:", outputs["text"])
            print("Text swapped:", outputs["text_swapped"])

            print("Event X: ", self.data[index]["event_X"])
            print("Relation:", outputs["temporal_relation"])
            print("Event Y: ", self.data[index]["event_Y"])
            print("::::::::::::::::::::::::::::::")
            print()

        return outputs


def load_dataset(
        data_root,
        clr,
        video_dir="activitynet-1.3/v1-3",
        feat_dir="activitynet-1.3/feat/feat_how2_s3d/",
        split_dir="activitynet-1.3/initial_release_data",
        CL_split_dir="CL_data",
        mode="val", subset="temporal_1k", train_use_CL=False
    ):
    assert mode in ["train", "val", "test"]

    # Paths
    video_dir = os.path.join(data_root, video_dir,) 
    feat_dir = os.path.join(data_root, feat_dir,) 
    split_dir = os.path.join(data_root, split_dir,) 

    if mode == 'train': 
        # Define the split file path based on use_CL
        subset_path = None
        split_path = os.path.join(split_dir, CL_split_dir, f"activitynet+CL_{mode}.json" if train_use_CL else f"description_{mode}.json")
        division = train_use_CL

        dataset_instance = CL_ACTIVITYNET(
            video_dir=None,
            clr=clr,
            division=division,
            split_path=split_path,
            feat_dir=feat_dir,
            subset_path=subset_path,
            use_time_bdry=True,
            mode=mode
        )
        # dataset = dataset_instance.data
        # remained_dataset = dataset_instance.remained_data
        # delattr(dataset_instance, 'remained_data')
        # return dataset_instance, remained_dataset
        return dataset_instance
    else: 
        split_path = os.path.join(split_dir, f'activitynet_{mode}.json')
        assert subset is not None, \
        "subset should not be None for validation/test"
        subset_path = os.path.join(
            split_dir, f"activitynet_{mode}_{subset}.csv",
        )

        dataset = CL_ACTIVITYNET(
            video_dir=None,
            clr=None,
            division=None,
            split_path=split_path,
            feat_dir=feat_dir,
            subset_path=subset_path,
            use_time_bdry=True,
            mode=mode
        )
        return dataset


if __name__ == "__main__":
    from tqdm import tqdm
    from package.utils.log import print_update
    import argparse

    parser = argparse.ArgumentParser(description="Load data")
    parser.add_argument("--clr", type=float, required=True, help="Curriculum learning rate from 1.py")
    parser.add_argument("--train_use_CL", action='store_true', help="Whether to use Curriculum Learning")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "val", "test", "add"], help="Mode: train, val, test, add")
    parser.add_argument("--subset", type=str, default="temporal_1k", help="Subset name for val/test")
    args = parser.parse_args()
    clr = args.clr

    print_update("> TESTING ACTIVITYNET DATASET", color="green")
    data_root = "all_datasets"

    try:
        if args.mode == 'train':
            train_dataset, remained_dataset = load_dataset(data_root=data_root, mode=args.mode, subset=None, print_example=True, train_use_CL=args.train_use_CL, clr=clr)
        else:
            dataset = load_dataset(data_root=data_root, mode=args.mode, subset=args.subset, train_use_CL=False, clr=clr, print_example=True)
    # dataset = load_dataset(data_root=data_root, mode="val", subset="temporal_1k")
    # dataset = load_dataset(data_root=data_root, mode="test", subset="temporal_1k")
    except Exception as e:
        print_update(f"Error loading dataset: {e}", color="red")
        raise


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

    print_update("< FINISHED TESTING ACTIVITYNET DATASET", color="green")
