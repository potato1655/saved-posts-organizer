/**
 * Isolated Instagram DOM selectors.
 * Instagram changes class names and markup frequently — update ONLY this file
 * when selectors break without touching extraction or overlay logic.
 */
window.INSTAGRAM_SELECTORS = Object.freeze({
  // Containers for posts in feed, modals, and saved pages
  postArticle: 'article, div[role="dialog"] article, main section article',
  postModalDialog: 'div[role="dialog"]',
  savedGridLinks: 'a[href*="/p/"], a[href*="/reel/"], a[href*="/tv/"]',

  // Post identity & metadata
  postLink: 'a[href*="/p/"], a[href*="/reel/"], a[href*="/tv/"]',
  authorLink: 'header a[href^="/"], a[role="link"][href^="/"] span',
  timestamp: 'time[datetime]',

  // Caption & hashtags
  captionContainers: [
    'h1',
    'div[data-testid="post-comment-root"] span',
    'ul li:first-child span',
    'span[dir="auto"]'
  ],
  hashtagLink: 'a[href*="/explore/tags/"]',

  // Comments list
  commentItems: 'ul ul li, div[role="button"] ~ ul li',
  commentAuthor: 'a[href^="/"]',
  commentText: 'span[dir="auto"]',

  // Media elements
  image: 'img[src]:not([alt*="profile picture"])',
  video: 'video[src], video source[src]',
  carouselNextButton: 'button[aria-label="Next"], button[aria-label*="Next"]',
  carouselIndicators: 'div[role="tablist"] div, ul li img',

  // Save button & Collection picker (used on Save click and Confirm-to-Move)
  saveButton: [
    'svg[aria-label="Save"]',
    'svg[aria-label="Remove"]',
    'button svg[aria-label*="Save"]',
    'div[role="button"] svg[aria-label*="Save"]'
  ],
  savedCollectionsNav: 'a[href*="/saved/"]',
  collectionListItems: 'div[role="dialog"] div[role="button"], div[role="menu"] div[role="button"]',
  addToCollectionButton: 'button:has(svg[aria-label*="Collection"]), div[role="button"]',
  collectionOptionByText: 'div[role="dialog"] span, div[role="dialog"] div[role="button"]'
});
