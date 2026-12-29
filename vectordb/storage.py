"""
This module provides the Storage class for saving and loading data to and from a disk.
"""

# pylint: disable = line-too-long, trailing-whitespace, trailing-newlines, line-too-long, missing-module-docstring, import-error, too-few-public-methods, too-many-instance-attributes, too-many-locals

from typing import List, Dict, Any
import errno
import pickle
import os
import shutil
import uuid


class Storage:
    """
    A class to handle saving and loading data to and from a memory file.
    """

    def __init__(self, memory_file: str = "long_memory.pkl"):
        """
        Initializes the Storage with a specified memory file.

        :param memory_file: a string containing the path to the memory file.
        """
        self.memory_file = memory_file

    def save_to_disk(self, data: List[Dict[str, Any]]):
        """
        Saves a list of dictionaries containing data to the memory file.
        Writes a temporary file and then replaces the memory file with it, so a failed
        save leaves the previous contents in place.

        :param data: a list of dictionaries to be saved.
        """
        # Resolve symlinks so the link's target is replaced, not the link itself.
        target = os.path.realpath(self.memory_file)
        # os.replace only needs directory permissions, so check the file itself.
        if os.path.exists(target) and not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), target)
        # Same directory as the target, because os.replace cannot cross filesystems.
        temp_file = os.path.join(os.path.dirname(target), f".{uuid.uuid4().hex}.tmp")
        try:
            with open(temp_file, "xb") as file_handler:
                if os.path.exists(target):
                    shutil.copymode(target, temp_file)
                pickle.dump(data, file_handler)
                file_handler.flush()
                os.fsync(file_handler.fileno())
            os.replace(temp_file, target)
        except BaseException:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            raise

    def load_from_disk(self) -> List[Dict[str, Any]]:
        """
        Loads the data from the memory file as a list of dictionaries.
        A missing or zero-byte file loads as an empty list. A corrupt file raises.

        :return: a list of dictionaries containing the data loaded from the memory file.
        """
        if not os.path.exists(self.memory_file) or os.path.getsize(self.memory_file) == 0:
            return []
        with open(self.memory_file, "rb") as file_handler:
            data = pickle.load(file_handler)
        return data
