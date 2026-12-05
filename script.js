// JavaScript is how the page behaves


// ambient glow positioning

const glow = document.querySelector(".page-glow");
const outerFrame = document.querySelector(".outer-frame");

function updateGlowPosition() {
    if (!glow || !outerFrame) return;

    const frameRect = outerFrame.getBoundingClientRect();

    glow.style.left = `${frameRect.right - glow.offsetWidth + 30}px`;
}

window.addEventListener("resize", updateGlowPosition);
window.addEventListener("scroll", updateGlowPosition, { passive: true });


// Show navbar after scrolling past the introduction
const navbar = document.querySelector(".nav-bar");
const intro = document.querySelector("#intro");


if (navbar) {
    if (document.body.classList.contains("chat-page")) {
        navbar.classList.add("nav-visible");
    } else if (intro) {
        const observer = new IntersectionObserver(([entry]) => {
            navbar.classList.toggle("nav-visible", !entry.isIntersecting);
        });

        observer.observe(intro);
    }
}

// stacked hero card animation

const heroStack = document.querySelector(".hero-stack");
const heroCards = document.querySelectorAll(".hero-stack .stack-card");

const stickyTop = 120;

let heroAnimationFrame = null;

function updateHeroStack() {
    if (!heroStack || heroCards.length < 2) return;

    const cardHeight = heroCards[0].offsetHeight;

    if (!cardHeight) return;

    const progressValues = Array.from(heroCards).map((card, index) => {
        if (index === 0) return 0;

        const rect = card.getBoundingClientRect();
        const start = stickyTop + cardHeight * 1.2;

        return Math.max(
            0,
            Math.min(1, (start - rect.top) / (start - stickyTop))
        );
    });

    heroCards.forEach((card, index) => {
        let totalProgress = 0;

        for (let i = index + 1; i < heroCards.length; i++) {
            totalProgress += progressValues[i];
        }

        const stackDepth = Math.min(totalProgress, 3);

        const stackOffset = stackDepth * 14;
        const scale = 1 - stackDepth * 0.06;

        card.style.zIndex = index + 1;

        card.style.transform = `
            translateY(${-stackOffset}px)
            scale(${scale})
        `;
    });
}

function requestHeroUpdate() {
    if (heroAnimationFrame !== null) return;

    heroAnimationFrame = requestAnimationFrame(() => {
        updateHeroStack();
        heroAnimationFrame = null;
    });
}

// project card scroll reveal animation

const projectCards = document.querySelectorAll("#projects .project-card");

if (projectCards.length) {
    const projectObserver = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (entry.isIntersecting) {
                entry.target.classList.add("visible");
            } else {
                entry.target.classList.remove("visible");
            }
        });
    }, {
        threshold: 0,
        rootMargin: "-50px 0px -50px 0px"
    });

    projectCards.forEach((card) => {
        projectObserver.observe(card);
    });
}

// Scroll and resize listeners
window.addEventListener("scroll", requestHeroUpdate, {
    passive: true
});

window.addEventListener("resize", requestHeroUpdate);


// initalize after page load
function initializeLayout() {
    updateGlowPosition();
    updateHeroStack();
}

// Wait for the page and its resources
window.addEventListener("load", initializeLayout);

// Recalculate when custom fonts finish loading
if (document.fonts) {
    document.fonts.ready.then(() => {
        requestHeroUpdate();
        updateGlowPosition();
    });
}

// Recalculate when images finish loading
document.querySelectorAll("img").forEach(image => {
    if (!image.complete) {
        image.addEventListener("load", requestHeroUpdate, { once: true });
        image.addEventListener("error", requestHeroUpdate, { once: true });
    }
});

// Watch for changes in hero card dimensions
if (heroStack && "ResizeObserver" in window) {
    const heroResizeObserver = new ResizeObserver(() => {
        requestHeroUpdate();
    });

    heroCards.forEach(card => {
        heroResizeObserver.observe(card);
    });
}

// Initial positioning without waiting for the load event
initializeLayout();


// chatbot
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const chatMessages = document.getElementById("chat-messages");
const sendButton = document.getElementById("send-button");

if (chatForm && chatInput && sendButton && chatMessages) {
    chatForm.addEventListener("submit", async function (event) {
        event.preventDefault();

        const message = chatInput.value.trim();

        if (!message || sendButton.disabled) return;

        const chatInterface = document.querySelector(".chat-interface");

        if (chatMessages) {
            chatMessages.innerHTML = "";
        }

        if (chatInterface) {
            chatInterface.classList.add("has-started");
        }

        const emptyState = document.getElementById("chat-empty-state");

        if (emptyState) {
            emptyState.remove();
        }

        addMessage(message, "user-message");

        chatInput.value = "";

        sendButton.disabled = true;
        sendButton.classList.add("is-loading");

        try {
            const response = await fetch("https://lexie-portfolio-chatbot-api.onrender.com/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ message: message })
            });

            if (!response.ok) {
                throw new Error("Failed to get chatbot response");
            }

            const data = await response.json();

            const typingIndicator = showTypingIndicator();

                await new Promise(resolve => setTimeout(resolve, 600));

                typingIndicator.remove();

                const botMessage = await typeMessage(
                    typeof data.answer === "string"
                        ? data.answer
                        : "I'm sorry, something went wrong with my response.",
                    "bot-message"
                );

            switch (data.action) {
                case "projects":
                    await showProjectCard(data.action);
                    break;

                case "contact":
                    addContactLinks(botMessage);
                    break;

                case "f1-project":
                case "chatbot-project":
                case "experience":
                    navigateToSection(data.action);
                    break;

                case "genera_question":
                default:
                    break;
            }

        } catch (error) {
            console.error("Chatbot error:", error);

            addMessage(
                "Sorry, I couldn't connect to the chatbot. Please try again.",
                "bot-message"
            );

        } finally {
            sendButton.disabled = false;
            sendButton.classList.remove("is-loading");
        }
    });
}


// add chat message

function addMessage(message, className) {
    const messageElement = document.createElement("div");

    messageElement.classList.add("message", className);

    const paragraph = document.createElement("p");

    paragraph.textContent = message;

    messageElement.appendChild(paragraph);

    if (chatMessages) {
        chatMessages.appendChild(messageElement);

        chatMessages.scrollTo({
            top: chatMessages.scrollHeight,
            behavior: "smooth"
        });
    }

    return messageElement;
}

// Typing effect for chatbot responses
async function typeMessage(message, className) {
    const messageElement = document.createElement("div");
    messageElement.classList.add("message", className);

    const paragraph = document.createElement("p");
    messageElement.appendChild(paragraph);

    chatMessages.appendChild(messageElement);

    for (let i = 0; i < message.length; i++) {
        paragraph.textContent += message[i];

        chatMessages.scrollTo({
            top: chatMessages.scrollHeight,
            behavior: "auto"
        });

        await new Promise(resolve => setTimeout(resolve, 18));
    }

    return messageElement;
}

function showTypingIndicator() {
    const indicator = document.createElement("div");
    indicator.classList.add("message", "bot-message", "typing-indicator");

    indicator.innerHTML = `
        <span></span>
        <span></span>
        <span></span>
    `;

    chatMessages.appendChild(indicator);

    chatMessages.scrollTo({
        top: chatMessages.scrollHeight,
        behavior: "smooth"
    });

    return indicator;
}



// Display project cards in the chatbot
async function showProjectCard(action) {
    if (action !== "projects") return;

    try {
        const response = await fetch("index.html");

        if (!response.ok) {
            throw new Error("Could not load portfolio projects");
        }

        const html = await response.text();
        const parser = new DOMParser();

        const documentCopy = parser.parseFromString(
            html,
            "text/html"
        );

        // Clone the entire showcase section to preserve its structure
        const showcaseSection = documentCopy.querySelector(
            ".showcase-section"
        );

        if (!showcaseSection) {
            throw new Error("Project showcase section not found");
        }

        const projectContainer = document.createElement("div");

        projectContainer.classList.add(
            "message",
            "bot-message",
            "chat-project-grid"
        );

        const clonedSection = showcaseSection.cloneNode(true);

        // Make sure cloned cards are visible
        clonedSection.querySelectorAll(".project-card").forEach(card => {
            card.classList.add("visible");
            card.style.opacity = "1";
            card.style.transform = "none";
        });

        projectContainer.appendChild(clonedSection);
        chatMessages.appendChild(projectContainer);

    } catch (error) {
        console.error("Project grid error:", error);
    }
}

// Navigate to portfolio sections
function navigateToSection(action) {
    const validSections = [
        "f1-project",
        "chatbot-project",
        "experience"
    ];

    if (!validSections.includes(action)) return;

    window.location.href = `index.html#${action}`;
}




// Add contact links

function addContactLinks(messageElement) {
    const navBar = document.createElement("span");

    navBar.classList.add("nav-bar");

    const linkContainer = document.createElement("div");

    linkContainer.classList.add("contact-pill");

    linkContainer.style.width = "fit-content";
    linkContainer.style.flex = "0 0 auto";

    linkContainer.innerHTML = `
        <a href="mailto:lexieiniba@gmail.com" aria-label="Email me">
            <svg xmlns="http://www.w3.org/2000/svg"
                width="18" height="18" viewBox="0 0 24 24"
                fill="none" stroke="currentColor"
                stroke-width="1.8" stroke-linecap="round"
                stroke-linejoin="round">
                <rect x="3" y="5" width="18" height="14" rx="2"/>
                <path d="m3 7 9 6 9-6"/>
            </svg>
        </a>

        <a href="https://github.com/lexieiniba"
            target="_blank" rel="noopener noreferrer"
            aria-label="GitHub">
            <svg xmlns="http://www.w3.org/2000/svg"
                width="18" height="18" viewBox="0 0 24 24"
                fill="currentColor">
                <path d="M12 .9a11.1 11.1 0 0 0-3.51 21.63c.55.1.76-.24.76-.53v-2.07c-3.1.67-3.75-1.32-3.75-1.32-.5-1.28-1.23-1.62-1.23-1.62-1.01-.69.08-.68.08-.68 1.12.08 1.71 1.15 1.71 1.15.99 1.7 2.6 1.21 3.23.93.1-.72.39-1.21.71-1.49-2.48-.28-5.09-1.24-5.09-5.52 0-1.22.44-2.21 1.15-2.99-.12-.28-.5-1.42.11-2.95 0 0 .94-.3 3.05 1.14a10.6 10.6 0 0 1 5.55 0c2.11-1.44 3.05-1.14 3.05-1.14.61 1.53.23 2.67.11 2.95.72.78 1.15 1.77 1.15 2.99 0 4.29-2.62 5.24-5.11 5.51.4.35.76 1.03.76 2.08V22c0 .29.2.63.77.52A11.1 11.1 0 0 0 12 .9Z"/>
            </svg>
        </a>

        <a href="https://www.linkedin.com/in/lexie-iniba-26346b412/"
            target="_blank" rel="noopener noreferrer"
            aria-label="LinkedIn">
            <svg xmlns="http://www.w3.org/2000/svg"
                width="18" height="18" viewBox="0 0 24 24"
                fill="currentColor">
                <path d="M20.45 2H3.55C2.69 2 2 2.68 2 3.52v16.96c0 .84.69 1.52 1.55 1.52h16.9c.86 0 1.55-.68 1.55-1.52V3.52c0-.84-.69-1.52-1.55-1.52ZM7.93 18.5H4.96V9h2.97v9.5ZM6.45 7.7a1.72 1.72 0 1 1 0-3.44 1.72 1.72 0 0 1 0 3.44ZM19 18.5h-2.96v-4.62c0-1.1-.02-2.51-1.53-2.51-1.53 0-1.77 1.2-1.77 2.43v4.7H9.78V9h2.84v1.3h.04c.4-.75 1.36-1.53 2.8-1.53 3 0 3.54 1.97 3.54 4.53v5.2Z"/>
            </svg>
        </a>
    `;

    navBar.appendChild(linkContainer);

    const paragraph = messageElement.querySelector("p");

    if (paragraph) {
        paragraph.appendChild(navBar);
    }

    if (chatMessages) {
        chatMessages.scrollTo({
            top: chatMessages.scrollHeight,
            behavior: "smooth"
        });
    }
}
