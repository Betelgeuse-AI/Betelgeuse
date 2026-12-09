<script lang="ts">
	import { APP_NAME } from '#lib/constants/index.ts';
</script>

<svelte:head>
	<title>Monitor - {APP_NAME}</title>
</svelte:head>

<!-- the server's Betelgeuse dashboard, embedded so it opens from the sidebar -->
<iframe class="h-[100dvh] w-full border-0" src="./betelgeuse" title="Server monitor"></iframe>
