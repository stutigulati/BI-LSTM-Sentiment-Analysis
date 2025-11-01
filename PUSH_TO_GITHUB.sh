#!/bin/bash
# Script to push to GitHub
# Replace YOUR_USERNAME and YOUR_REPO_NAME with your actual values

echo "Enter your GitHub username:"
read GITHUB_USERNAME

echo "Enter your repository name:"
read REPO_NAME

# Add remote and push
git remote add origin https://github.com/$GITHUB_USERNAME/$REPO_NAME.git
git branch -M main
git push -u origin main

echo "✅ Done! Your code is now on GitHub at:"
echo "https://github.com/$GITHUB_USERNAME/$REPO_NAME"

