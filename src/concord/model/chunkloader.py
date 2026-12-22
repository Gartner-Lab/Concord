import numpy as np
from .dataloader import DataLoaderManager # Keep this import

class ChunkLoader:
    """Shuffle rows, materialize each AnnData chunk and build a sampler per chunk.

    Each iteration yields a training loader, optional validation loader and
    original row positions. Chunking can change batch composition and the number
    of optimizer and scheduler updates. A backed file can still load entire
    layers or sparse matrices during slicing.
    """
    def __init__(self, adata, data_manager: DataLoaderManager, chunk_size: int):
        """
        Initializes the ChunkLoader.

        Args:
            adata (AnnData): The large, potentially backed AnnData object.
            data_manager (DataLoaderManager): A pre-initialized manager responsible for 
                                              turning an AnnData chunk into DataLoaders.
            chunk_size (int): The number of observations (cells) per chunk.
        """
        self.adata = adata
        self.data_manager = data_manager
        if (isinstance(chunk_size, (bool, np.bool_))
                or not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1):
            raise ValueError("chunk_size must be a positive integer.")
        self.chunk_size = int(chunk_size)

        # An AnnData slice can renumber categories if a chunk lacks a rare label.
        if data_manager.category_levels is None:
            keys = [data_manager.domain_key, data_manager.class_key,
                    *(data_manager.covariate_keys or ())]
            data_manager.category_levels = {
                key: adata.obs[key].astype("category", copy=False).cat.categories
                for key in keys if key is not None
            }

        self.total_samples = self.adata.n_obs
        self.num_chunks = (self.total_samples + self.chunk_size - 1) // self.chunk_size
        self.indices = np.arange(self.total_samples)

    def __len__(self):
        """Returns the total number of chunks."""
        return self.num_chunks

    def __iter__(self):
        """Shuffles indices at the beginning of each epoch (iteration)."""
        np.random.shuffle(self.indices)
        self.current_chunk_idx = 0
        return self

    def __next__(self):
        """Loads the next chunk into memory and processes it."""
        if self.current_chunk_idx >= self.num_chunks:
            raise StopIteration

        # 1. Define the slice for the current chunk
        start_idx = self.current_chunk_idx * self.chunk_size
        end_idx = min(start_idx + self.chunk_size, self.total_samples)
        chunk_indices = self.indices[start_idx:end_idx]

        # 2. Load ONLY this chunk from disk into memory
        chunk_adata = self.adata[chunk_indices].to_memory()

        # 3. Use the single, persistent DataLoaderManager to process the chunk
        train_loader, val_loader, _ = self.data_manager.anndata_to_dataloader(chunk_adata)
        
        self.current_chunk_idx += 1
        
        # 4. Yield the dataloaders for this chunk and the original indices
        return train_loader, val_loader, chunk_indices
    