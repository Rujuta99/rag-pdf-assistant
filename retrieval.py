
import numpy as np

def retrieve_similar_chunks(query, index, metadata_list, get_embedding_fn, k=5):
    
    query_vector = get_embedding_fn(query)
    distances, indices = index.search(np.array([query_vector], dtype='float32'), k)
    
    results = []
    for idx in indices[0]:
        results.append(metadata_list[idx])
    return results
