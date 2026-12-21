#pragma once

#include "llama.h"
#include <string>

// Glimmer uses recipient headers rather than <think> delimiters.
struct glimmer_phases {
    enum phase { transition, reasoning, final_text, commentary, tool, source, tool_source };
    static const char * name(phase p) {
        static const char * names[] = {"transition", "reasoning", "final", "commentary", "tool", "code", "tool_code"};
        return names[p];
    }

    phase channel = final_text;
    std::string text;
    bool code = false;
    bool in_reasoning() const { return channel == reasoning; }

    phase observe(const llama_vocab * vocab, llama_token token) {
        const std::string piece = llama_vocab_get_text(vocab, token);
        if (piece == "<|start|>" || piece == "<|eom|>" || piece == "<|eot|>") {
            channel = transition;
            text.clear();
            code = false;
            return transition;
        }
        if (piece == "<|message|>" && channel == transition) {
            const auto eq = text.rfind('=');
            const auto recipient = eq == std::string::npos ? "user" : text.substr(eq + 1);
            channel = recipient == "self" ? reasoning : recipient == "user" ? final_text :
                      recipient == "commentary" ? commentary : tool;
            text.clear();
            return transition;
        }
        if (channel == reasoning) return reasoning;
        // Keep a bounded tail for delimiters split across tokens. Never log its contents.
        text += piece;
        if (text.size() > 128) text.erase(0, text.size() - 128);
        if (channel == transition) return transition;
        if (channel == tool) {
            if (text.find("name=\"content\">") != std::string::npos || text.find("name=\"newText\">") != std::string::npos) {
                code = true;
                text.clear();
            } else if (text.find("</atem:parameter>") != std::string::npos) {
                code = false;
                text.clear();
            }
            return code ? tool_source : tool;
        }
        if (text.find("```") != std::string::npos) {
            code = !code;
            text.clear();
            return transition;
        }
        return code ? source : channel;
    }
};
