import nltk

def main():
    # Download the NLTK resources used by the preprocessing module.
    for resource in ("stopwords", "wordnet", "omw-1.4"):
        print(f"Downloading NLTK resource: {resource}")
        nltk.download(resource, quiet=False)
    print("NLTK resources are ready.")

if __name__ == "__main__":
    main()
