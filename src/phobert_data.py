"""Dataset và bộ tạo batch dùng chung cho huấn luyện, đánh giá."""
import torch
from torch.utils.data import Dataset
from src.phobert_common import MAX_LENGTH


class NewsDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return row.title_segmented if isinstance(row.title_segmented, str) else "", row.content_segmented if isinstance(row.content_segmented, str) else "", int(row.label_id)


def make_collator(tokenizer):
    def collate(rows):
        titles, contents, labels = zip(*rows)
        batch = tokenizer(list(titles), text_pair=list(contents), max_length=MAX_LENGTH,
                          truncation="longest_first", padding=True, return_tensors="pt", verbose=False)
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch
    return collate

