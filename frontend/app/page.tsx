import Classifier from "@/components/Classifier";

export default function Home() {
  return (
    <main>
      <header>
        <h1>What is in this picture?</h1>
        <p>
          Upload a photo and a network trained on ImageNet will name its three
          best guesses out of 1,000 categories.
        </p>
      </header>
      <Classifier />
    </main>
  );
}
