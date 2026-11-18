# Author: Hannes Ovrén <hannes.ovren@foi.se>

from pathlib import Path
import json
from dataclasses import dataclass

import numpy as np
import tonic
from torch.utils.data import Dataset

class PEDRo(tonic.Dataset):
    sensor_size = (346, 260, 2)  # Note: The full resolution is higher    
    event_dtype = np.dtype([("t", np.int64), ("x", np.int16), ("y", np.int16), ("p", bool)])
    ordering = event_dtype.names
    __valid_splits = ('train', 'val', 'test')

    def __init__(self, 
                 save_to: str,
                 split: str,
                 *,
                 time_delta_us=None,
                 normalize_time=False,
                 transform=None):
        super().__init__(save_to, transform=transform)

        if not split in self.__valid_splits:
            raise ValueError(f"{split=} is not a valid split. Accepts {self.__valid_splits}")

        self.split = split
        self.time_delta_us = time_delta_us
        self.normalize_time = normalize_time
        
        self.folder_name = self.split

        if not self._check_exists():
            raise NotImplementedError(f"Dataset does not exist and downloading is currently not supported")
            self.download()

        self._load_files()


    def _load_files(self):
        numpy_directory = Path(self.location_on_system) / 'numpy' / self.folder_name
        self.numpy_files = sorted(list(numpy_directory.glob('*.npy')))
        xml_directory = Path(self.location_on_system) / 'xml' / self.folder_name
        self.xml_files = sorted(list(xml_directory.glob('*.xml')))

        def get_fno(path):
            return int(path.name[5:-4])

        #print(f'{len(self.numpy_files)=} {len(self.xml_files)=}')
        for npy, xml in zip(self.numpy_files, self.xml_files):
            npy_fno = get_fno(npy)
            xml_fno = get_fno(xml)
            if not npy_fno == xml_fno:
                raise ValueError(f"Unaligned npy and xml files")


    def _check_exists(self) -> bool:
        path = Path(self.location_on_system)
        #print(f"{path=}")
        return path.exists()
    

    def __len__(self) -> int:
        return len(self.numpy_files)
    

    def __getitem__(self, index):
        numpy_path = self.numpy_files[index]
        xml_path = self.xml_files[index]

        data = np.load(numpy_path)
        events = np.lib.recfunctions.unstructured_to_structured(data, self.event_dtype)

        # Only take last x microseconds
        if self.time_delta_us is not None:
            time_mask = events["t"] > (events["t"][-1] - self.time_delta_us)
            events = events[time_mask]

        if self.normalize_time:
            events['t'] -= events['t'][0]   

        bboxes = self._get_bboxes(xml_path)        

        if self.transform is not None:
            events = self.transform(events) 
        return events, bboxes


    def _get_bboxes(self, path: Path):
        import xml.etree.ElementTree as ET
        tree = ET.parse(path) 
        root = tree.getroot() # get root object
        bbox_coordinates = []
        for member in root.findall('object'):
            class_name = member[0].text # class name
                
            # bbox coordinates
            xmin = int(member[4][0].text)
            ymin = int(member[4][1].text)
            xmax = int(member[4][2].text)
            ymax = int(member[4][3].text)
            # store data in list
            bbox_coordinates.append([class_name, xmin, ymin, xmax, ymax])
        return bbox_coordinates


@dataclass
class Sample:
    pedro_index: int
    label: int
    bbox: tuple[int]

SAMPLE_BACKGROUND = 0
SAMPLE_FOREGROUND = 1

class SpeckPEDRo(Dataset):
    sensor_size = (128, 128, 2)

    def __init__(self, 
                 speck_pedro_dir: Path,
                 pedro_save_to: Path,
                 split: str,
                 *,
                 time_delta_us=40_000,
                 normalize_time=False,
                 transform=None):        
        self._pedro = PEDRo(str(pedro_save_to), split, time_delta_us=time_delta_us, normalize_time=normalize_time)
        self.data_dir = Path(speck_pedro_dir)
        self.transform = transform
        self.samples = self._load_samples()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        # Get events from original PEDRo sample
        sample = self.samples[index]
        events, _ = self._pedro[sample.pedro_index]

        # Crop to bbox
        xmin, ymin, xmax, ymax = sample.bbox
        mask = (events["x"] >= xmin) & (events["x"] < xmax) & (events["y"] >= ymin) & (events["y"] < ymax)
        events_cropped = events[mask]
        events_cropped["x"] -= xmin
        events_cropped["y"] -= ymin

        # Transform and get label
        events_transformed = self.transform(events_cropped)        
        return events_transformed, sample.label

    def _load_samples(self):
        path = self.data_dir / f'speck_samples_{self._pedro.folder_name}.json'
        with path.open('r') as f:
            data = json.load(f)

        all_samples = []
        for stype, samples in ((SAMPLE_BACKGROUND, data["background"]), 
                               (SAMPLE_FOREGROUND, data["foreground"])):
            for s in samples:
                all_samples.append(
                    Sample(
                        pedro_index=s["index"],
                        label=stype,
                        bbox=tuple(s["bbox"])
                    )
                )
        return all_samples