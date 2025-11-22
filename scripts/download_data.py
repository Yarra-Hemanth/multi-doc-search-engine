"""
Download and save the 20 Newsgroups dataset as text files.
"""
import os
import sys
from sklearn.datasets import fetch_20newsgroups

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def download_and_save_dataset():
    """Download 20 Newsgroups and save as individual text files."""
    print("Downloading 20 Newsgroups dataset...")
    
    # Download both train and test subsets
    train_data = fetch_20newsgroups(subset='train', remove=('headers', 'footers', 'quotes'))
    test_data = fetch_20newsgroups(subset='test', remove=('headers', 'footers', 'quotes'))
    
    # Combine both subsets
    all_data = list(train_data.data) + list(test_data.data)
    all_targets = list(train_data.target) + list(test_data.target)
    
    print(f"Total documents: {len(all_data)}")
    
    # Create docs directory
    os.makedirs(config.DOCS_DIR, exist_ok=True)
    
    # Save each document as a separate file
    print(f"Saving documents to {config.DOCS_DIR}...")
    
    for idx, (text, category) in enumerate(zip(all_data, all_targets)):
        # Create filename with category
        category_name = train_data.target_names[category]
        filename = f"doc_{idx:05d}_{category_name}.txt"
        filepath = os.path.join(config.DOCS_DIR, filename)
        
        # Save document
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(text)
    
    print(f"Successfully saved {len(all_data)} documents!")
    print(f"Documents are in: {config.DOCS_DIR}")
    
    # Print category distribution
    print("\nCategory distribution:")
    from collections import Counter
    category_counts = Counter([train_data.target_names[t] for t in all_targets])
    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count} documents")

if __name__ == '__main__':
    download_and_save_dataset()