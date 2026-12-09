import ChatPage from "@/features/chat/ChatPage";

// 对话助手是单页应用: 直接就是聊天界面。
// 它是 Mnemos 的接入调试客户端，使用真实 tenant/user/API Key 请求后端，
// 右侧栏透视真实的记忆召回、注入和抽取过程。
export default function App() {
  return <ChatPage />;
}
